import re
import sys
import json
from typing import List, Dict, Optional
import anthropic
import metering


class LLMService:
    def __init__(self, api_key: str):
        self.client = anthropic.AsyncAnthropic(api_key=api_key)
        self.fast_model = "claude-haiku-4-5-20251001"
        self.smart_model = "claude-sonnet-5"
        self._alias_cache: Dict[str, List[str]] = {}

    async def _create(self, **kwargs):
        response = await self.client.messages.create(**kwargs)
        metering.record(kwargs.get("model", ""), response.usage.input_tokens, response.usage.output_tokens)
        return response

    async def query_about_category(self, question: str) -> str:
        """Send a category question to Claude and get a ranked response."""
        response = await self._create(
            model=self.fast_model,
            max_tokens=800,
            messages=[{
                "role": "user",
                "content": (
                    f"{question}\n\n"
                    "Provide a comprehensive answer with the top options ranked. "
                    "Use numbered rankings (1., 2., 3. …) where appropriate."
                )
            }]
        )
        return response.content[0].text

    @staticmethod
    def _term_regex(term: str) -> "re.Pattern":
        """Whole-word, case-insensitive match for a brand name, so "Chase" does not
        match inside "purchase". Spaces match any run of whitespace."""
        body = r"\s+".join(re.escape(part) for part in term.split())
        return re.compile(r"(?<![a-z0-9])" + body + r"(?![a-z0-9])", re.IGNORECASE)

    @staticmethod
    def _search_terms(brand: str, aliases: Optional[List[str]] = None) -> List[str]:
        """The brand as typed, its two-word core ("Chase Sapphire Card" -> "chase sapphire"),
        and any aliases such as "AmEx" / "American Express"."""
        terms: List[str] = []
        def add(t: str) -> None:
            t = " ".join(t.lower().split())
            if t and t not in terms:
                terms.append(t)
        add(brand)
        words = brand.lower().split()
        if len(words) > 1:
            core = " ".join(words[:2])
            if len(core) > 3:
                add(core)
        for alias in aliases or []:
            add(alias)
        return terms

    def extract_mentions(self, text: str, brand: str, aliases: Optional[List[str]] = None) -> Dict:
        """Brand mention, position and frequency in one response, counting aliases too."""
        text_lower = text.lower()
        terms = self._search_terms(brand, aliases)
        patterns = {t: self._term_regex(t) for t in terms}
        matched = [t for t in terms if patterns[t].search(text_lower)]
        if not matched:
            return {"mentioned": False, "position": None, "count": 0}

        # Count each mention once even if several aliases overlap ("American Express" / "Express").
        spans = sorted(
            (m.start(), m.end()) for t in matched for m in patterns[t].finditer(text_lower)
        )
        count, last_end = 0, -1
        for a, b in spans:
            if a >= last_end:
                count += 1
                last_end = b

        # Best (lowest) position over every name the brand goes by.
        position = min(self._find_position(text_lower, t) for t in matched)
        return {"mentioned": True, "position": position, "count": count}

    # A list-item marker at the start of a line, tolerating markdown noise in front of it:
    # "1. X", "### 2. **X**", "**3. X**", "   4) X", "- 5. X".
    _ITEM_MARKER = re.compile(r'^[\s#>*\-]*(\d{1,2})[.)]\s', re.MULTILINE)
    _MAX_POSITION = 10  # beyond rank 10 the score gives no position credit anyway

    def _find_position(self, text_lower: str, term: str) -> int:
        """Rank of the brand in the response, 1 = recommended first.

        1. Brand sits inside a numbered list item -> that item's number.
        2. Response has a numbered list but the brand is only mentioned outside it ->
           just after the last ranked item.
        3. No numbered list -> paragraph in which the brand first appears.
        """
        term_re = self._term_regex(term)
        item_re = re.compile(
            r'^[\s#>*\-]*(\d{1,2})[.)]\s+[^\n]{0,60}?' + term_re.pattern, re.MULTILINE | re.IGNORECASE
        )
        m = item_re.search(text_lower)
        if m:
            return int(m.group(1))

        numbers = [int(n) for n in self._ITEM_MARKER.findall(text_lower)]
        if len(numbers) >= 2:
            return min(self._MAX_POSITION, max(numbers) + 1)

        first = term_re.search(text_lower)
        idx = first.start() if first else 0
        paragraphs_before = len(re.findall(r'\n\s*\n', text_lower[:idx]))
        return min(self._MAX_POSITION, paragraphs_before + 1)

    @staticmethod
    def _join_responses(responses: List[str], total_chars: int = 60_000) -> str:
        """Concatenate every response for an analysis prompt, sharing the character budget
        evenly so no provider is cut off entirely (truncating the joined text silently
        dropped every response after the first couple)."""
        if not responses:
            return ""
        per_response = max(1500, total_chars // len(responses))
        return "\n\n---\n\n".join(
            f"[Response {i}]\n{r[:per_response]}" for i, r in enumerate(responses, 1)
        )

    async def extract_competitors(self, responses: List[str], brand: str) -> List[str]:
        """Ask Claude to identify competitor brands mentioned across the responses."""
        combined = self._join_responses(responses)
        prompt = (
            f'List the brands, companies, or products that these AI responses offer as options or '
            f'alternatives to "{brand}" (competitors that sell the same kind of product or service). '
            f'Exclude "{brand}" itself, and exclude non-competitors such as review sites, rating agencies, '
            f'regulators, publishers, comparison sites, retailers, and generic terms. '
            f'Include every one the responses mention, up to 30; their order does not matter. '
            f'Return ONLY a JSON array of unique proper names.\n\n'
            f"Responses:\n{combined}"
        )
        response = await self._create(
            model=self.fast_model,
            max_tokens=800,
            messages=[{"role": "user", "content": prompt}]
        )
        try:
            text = response.content[0].text.strip()
            m = re.search(r'\[.*\]', text, re.DOTALL)
            if m:
                brands = json.loads(m.group())
                # Only keep names that actually appear in the raw responses (hallucination guard)
                all_text = " ".join(responses).lower()
                return [b for b in brands if isinstance(b, str) and 1 < len(b) < 60 and b.lower() in all_text]
        except Exception:
            pass
        return []

    async def resolve_aliases(self, names: List[str]) -> Dict[str, List[str]]:
        """Other names the same brand goes by ("AmEx" -> "American Express"), keyed by lowercase
        name. Matching on exact text would miss them. Best effort: on any failure the brands are
        simply matched by the name as typed."""
        wanted = [n for n in dict.fromkeys(" ".join(n.split()) for n in names if n and n.strip())
                  if n.lower() not in self._alias_cache]
        if wanted:
            prompt = (
                "For each brand name below, list other names that people and AI assistants commonly use "
                "for the SAME brand: abbreviations, short forms, alternate spellings, former names, and the "
                "full name if the input is a short form.\n\n"
                "Rules:\n"
                "- Only names that unambiguously refer to this same company or product.\n"
                "- Never a single ordinary word, and never just one word cut from the name "
                "(for example 'booking' for Booking.com, 'express' for American Express, 'direct', 'first').\n"
                "- At most 5 per brand; leave out the input itself; use [] when there are none.\n\n"
                f"Brands: {json.dumps(wanted)}\n\n"
                "Return ONLY a JSON object that maps each brand, exactly as given, to an array of strings."
            )
            try:
                response = await self._create(
                    model=self.fast_model, max_tokens=1800,
                    messages=[{"role": "user", "content": prompt}],
                )
                text = next(b.text for b in response.content if b.type == "text")
                m = re.search(r"\{.*\}", text, re.DOTALL)
                parsed = json.loads(m.group()) if m else {}
                for name in wanted:
                    raw = parsed.get(name, [])
                    found: List[str] = []
                    name_words = re.findall(r"[a-z0-9]+", name.lower())
                    for alias in raw if isinstance(raw, list) else []:
                        alias = " ".join(str(alias).split())
                        alias_words = re.findall(r"[a-z0-9]+", alias.lower())
                        # A bare fragment of the name ("Booking" from "Booking.com") would match ordinary
                        # sentences, so it is never an alias.
                        fragment = len(alias_words) == 1 and len(name_words) > 1 and alias_words[0] in name_words
                        if (3 <= len(alias) <= 60 and not fragment and alias.lower() != name.lower()
                                and alias.lower() not in (a.lower() for a in found)):
                            found.append(alias)
                    self._alias_cache[name.lower()] = found[:5]
            except Exception as exc:
                print(f"resolve_aliases: skipped ({type(exc).__name__}: {exc})", file=sys.stderr)
        return {n.lower(): self._alias_cache.get(n.lower(), []) for n in names if n}

    @staticmethod
    def _alias_note(aliases: Optional[List[str]]) -> str:
        return f' (also referred to as: {", ".join(aliases)})' if aliases else ""

    async def analyze_sentiment(self, responses: List[str], brand: str, aliases: Optional[List[str]] = None) -> Dict:
        """Rate the AI's sentiment toward the brand across all responses."""
        combined = self._join_responses(responses)
        prompt = (
            f'Analyze the overall sentiment toward "{brand}"{self._alias_note(aliases)} in these AI responses. '
            f'If "{brand}" is not mentioned, use score 0 and label "neutral".\n\n'
            f'Return ONLY valid JSON: {{"score": 0.7, "label": "positive", "context": "one sentence"}}\n\n'
            f"Responses:\n{combined}"
        )
        response = await self._create(
            model=self.fast_model,
            max_tokens=200,
            messages=[{"role": "user", "content": prompt}]
        )
        try:
            text = response.content[0].text.strip()
            m = re.search(r'\{[^{}]+\}', text, re.DOTALL)
            if m:
                result = json.loads(m.group())
                if "score" in result and "label" in result:
                    return result
        except Exception:
            pass
        return {"score": 0.0, "label": "neutral", "context": "Sentiment could not be determined."}

    async def analyze_brand_positioning(self, responses: List[str], brand: str, query: str,
                                        aliases: Optional[List[str]] = None) -> Dict:
        """Analyze how the brand is framed — not just mentioned — across all responses."""
        combined = self._join_responses(responses)
        prompt = f"""Analyze how "{brand}"{self._alias_note(aliases)} is positioned in these AI-generated responses to the query: "{query}"

RESPONSES:
{combined}

Return ONLY a JSON object with this exact structure:
{{
  "framing": "authoritative" | "neutral" | "hedged" | "not_mentioned",
  "attributes": ["up to 5 short qualities the AI associates with {brand}"],
  "context_summary": "1-2 sentences describing how {brand} is positioned relative to competitors",
  "representative_quotes": ["up to 3 verbatim sentences from the responses that mention {brand}"]
}}

Framing definitions:
- authoritative: Brand is recommended first or described as "best / leading / top choice"
- neutral: Brand listed among options without strong endorsement
- hedged: Brand mentioned with qualifiers like "some prefer", "depending on your needs", "for specific use cases"
- not_mentioned: Brand does not appear in any response

Only use verbatim text for representative_quotes — copy the sentences exactly as they appear.
Return only the JSON object, no other text."""
        response = await self._create(
            model=self.fast_model,
            max_tokens=700,
            messages=[{"role": "user", "content": prompt}]
        )
        try:
            text = response.content[0].text.strip()
            m = re.search(r'\{.*\}', text, re.DOTALL)
            if m:
                result = json.loads(m.group())
                if "framing" in result:
                    result.setdefault("attributes", [])
                    result.setdefault("context_summary", "")
                    result.setdefault("representative_quotes", [])
                    result["representative_quotes"] = self._verify_quotes(
                        result["representative_quotes"], responses
                    )
                    return result
        except Exception:
            pass
        return {
            "framing": "not_mentioned",
            "attributes": [],
            "context_summary": "Positioning analysis could not be determined.",
            "representative_quotes": [],
        }

    def _verify_quotes(self, quotes: List[str], responses: List[str]) -> List[str]:
        """Remove quotes that don't appear in the raw responses (hallucination guard)."""
        combined = " ".join(responses).lower()
        verified = []
        window = 30
        for quote in quotes:
            q = re.sub(r'\s+', ' ', quote.strip().lower())
            # Normalize curly quotes to straight
            q = q.replace('“', '"').replace('”', '"').replace('‘', "'").replace('’', "'")
            if len(q) <= window:
                if q in combined:
                    verified.append(quote)
            else:
                # Accept if any 30-char chunk of the quote appears in responses
                if any(q[i:i+window] in combined for i in range(0, len(q) - window + 1, 10)):
                    verified.append(quote)
        return verified

    async def generate_opportunity_dimensions(self, query: str, brand: str) -> List[Dict]:
        """Generate 6 distinct query angles to map brand visibility across dimensions."""
        prompt = f"""You are a GEO (Generative Engine Optimization) strategist.

Given the original query "{query}" and brand "{brand}", generate exactly 6 natural query variations that explore different dimensions of this category.

Cover meaningfully different angles such as: value/price, specific audience (business, families, budget, etc.), trust/reputation, features/capabilities, mobile/technology experience, geographic or situational context.

Return ONLY a JSON array of exactly 6 objects:
[
  {{"dimension": "2-4 word label", "angle_query": "the full query a user would type"}}
]

Rules: each query must feel natural; no two queries should overlap significantly; dimension label must be short (2-4 words)."""
        response = await self._create(
            model=self.fast_model,
            max_tokens=500,
            messages=[{"role": "user", "content": prompt}]
        )
        try:
            text = response.content[0].text.strip()
            m = re.search(r'\[.*\]', text, re.DOTALL)
            if m:
                dims = json.loads(m.group())
                if isinstance(dims, list):
                    valid = [d for d in dims if "dimension" in d and "angle_query" in d]
                    if valid:
                        return valid[:6]
        except Exception:
            pass
        return []

    async def generate_clarifying_questions(self, query: str, locale: str) -> List[Dict]:
        """Predict the follow-up questions an AI assistant would ask before answering this query."""
        region_note = (
            f'The user\'s market is already known ({locale}), so do not ask about location.'
            if locale and locale != "Global (no region)"
            else "Do not ask about location."
        )
        prompt = f"""A user is about to ask an AI assistant this question:
"{query}"

List the 3 to 5 clarifying questions an AI assistant would most likely ask before giving a genuinely personalised recommendation. Pick the details that would change which brands get recommended (for example: who it is for, budget, type or tier, key requirements).

Rules:
- {region_note}
- Do not ask which brand the user prefers.
- Each question must be short and answerable in a few words.
- Do not repeat details already stated in the question.

Return ONLY a JSON array of objects:
[
  {{"question": "the question", "placeholder": "e.g. a short example answer"}}
]"""
        response = await self._create(
            model=self.fast_model,
            max_tokens=500,
            messages=[{"role": "user", "content": prompt}]
        )
        try:
            text = response.content[0].text.strip()
            m = re.search(r'\[.*\]', text, re.DOTALL)
            if m:
                items = json.loads(m.group())
                questions = []
                for item in items if isinstance(items, list) else []:
                    q = item.get("question") if isinstance(item, dict) else None
                    if isinstance(q, str) and q.strip():
                        ph = item.get("placeholder", "")
                        questions.append({
                            "question": q.strip()[:200],
                            "placeholder": ph.strip()[:80] if isinstance(ph, str) else "",
                        })
                return questions[:5]
        except Exception:
            pass
        return []

    async def generate_recommendations(self, eval_data: Dict) -> List[Dict]:
        """Generate GEO improvement recommendations using Claude Sonnet."""
        above = eval_data.get("competitors_above", [])
        above_scores = eval_data.get("competitors_above_scores", [])
        framing = eval_data.get("framing", "not_mentioned")
        attributes = eval_data.get("attributes", [])
        quotes = eval_data.get("representative_quotes", [])
        context_summary = eval_data.get("context_summary", "")
        sentiment_context = eval_data.get("sentiment_context", "")

        above_str = ", ".join(
            f"{c['name']} (score {c['score']:.0f})" for c in above_scores
        ) if above_scores else "None"

        quotes_str = "\n".join(f'  - "{q}"' for q in quotes[:3]) if quotes else "  (none found)"
        attrs_str = ", ".join(attributes) if attributes else "none identified"

        prompt = f"""You are a GEO (Generative Engine Optimization) strategist. Your job is to give brutally specific, immediately executable recommendations — not generic advice.

CURRENT STATE
Brand: {eval_data['brand']}
Query evaluated: "{eval_data['query']}"{eval_data.get('details_text', '')}
Visibility score: {eval_data['visibility_score']:.1f}/100  |  Mention rate: {eval_data['mention_rate']:.0%}  |  Avg position: {eval_data.get('avg_position') or 'not ranked'}
AI framing of brand: {framing}
Attributes AI associates with this brand: {attrs_str}
Sentiment: {eval_data.get('sentiment_label', 'neutral')} — {sentiment_context}
How brand is described: {context_summary}

HOW COMPETITORS RANK HIGHER
{above_str}

WHAT AI RESPONSES ACTUALLY SAY ABOUT THIS BRAND
{quotes_str}

TASK
Generate exactly 5 recommendations. Each must be grounded in the data above — reference specific gaps, competitors, or quote patterns.

Rules:
1. "action" must be a single concrete sentence starting with a verb (e.g. "Publish a dedicated comparison page titled '{eval_data['brand']} vs [competitor] for [use case]'")
2. "rationale" must explain WHY this specific action moves the GEO needle for this exact brand/query combination — mention the specific gap or pattern it addresses
3. "effort" = "quick" (< 1 week), "medium" (1–4 weeks), or "long" (1–3 months)
4. "category" = one of: Content Gap, Framing Fix, Competitor Response, Authority Building, Review & UGC
5. "priority" = "high", "medium", or "low" based on visibility impact

Return ONLY a valid JSON array of exactly 5 objects:
[
  {{
    "category": "...",
    "action": "single imperative sentence",
    "rationale": "2 sentences explaining the GEO impact for this specific brand/query",
    "effort": "quick | medium | long",
    "priority": "high | medium | low"
  }}
]"""
        response = await self._create(
            model=self.smart_model,
            max_tokens=2000,
            thinking={"type": "disabled"},  # thinking tokens would eat the budget before any JSON is written
            messages=[{"role": "user", "content": prompt}]
        )
        required = ("category", "action", "rationale", "effort", "priority")
        try:
            text = next(b.text for b in response.content if b.type == "text").strip()
            m = re.search(r'\[.*\]', text, re.DOTALL)
            if m:
                recs = json.loads(m.group())
                if isinstance(recs, list):
                    valid = [r for r in recs if isinstance(r, dict) and all(r.get(k) for k in required)]
                    if valid:
                        return valid
            print(f"generate_recommendations: unusable output, using fallback (stop_reason={response.stop_reason})", file=sys.stderr)
        except Exception as e:
            print(f"generate_recommendations: {type(e).__name__}: {e}, using fallback (stop_reason={response.stop_reason})", file=sys.stderr)

        brand = eval_data["brand"]
        query = eval_data["query"]
        return [
            {
                "category": "Content Gap",
                "action": f"Publish a dedicated long-form page answering '{query}' with {brand}'s specific differentiators and use-case examples.",
                "rationale": f"AI models surface brands whose web content directly and authoritatively answers the query. If {brand} lacks this page, it cannot be cited.",
                "effort": "medium",
                "priority": "high",
            },
            {
                "category": "Authority Building",
                "action": f"Pitch {brand} case studies or data reports to 3 top-tier industry publications this quarter.",
                "rationale": "AI training data weights authoritative third-party citations heavily. Earned mentions in publications like TechCrunch, G2, or niche trade press directly increase mention rate.",
                "effort": "long",
                "priority": "high",
            },
            {
                "category": "Review & UGC",
                "action": f"Run a structured campaign to collect 50 detailed reviews on G2 and Reddit that mention {brand}'s specific capabilities relevant to '{query}'.",
                "rationale": "User-generated content on high-DA forums is a primary training signal. Reviews that name specific features align {brand}'s profile with the query intent.",
                "effort": "medium",
                "priority": "medium",
            },
            {
                "category": "Framing Fix",
                "action": f"Update {brand}'s Wikipedia and Wikidata entry to explicitly include the use-case keywords from '{query}'.",
                "rationale": "Knowledge graph entries directly shape how AI models frame a brand. Missing or vague category associations keep the brand in 'hedged' or 'neutral' framing.",
                "effort": "quick",
                "priority": "medium",
            },
            {
                "category": "Competitor Response",
                "action": f"Create a comparison landing page '{brand} vs [top competitor]' targeting the exact query angle.",
                "rationale": "Comparison content is heavily indexed and cited by AI responses when users search competitive queries. It forces {brand} into the conversation alongside higher-ranked rivals.",
                "effort": "medium",
                "priority": "low",
            },
        ]
