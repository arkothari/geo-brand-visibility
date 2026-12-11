import asyncio
import logging
import re
from typing import Optional, Dict, List
from services.llm_service import LLMService
from services.providers.base import LLMProvider

logger = logging.getLogger("geo")


class BrandEvaluator:
    def __init__(self, llm_service: LLMService, providers: List[LLMProvider]):
        self.llm = llm_service
        self.providers = providers

    async def evaluate(
        self,
        query: str,
        brand: str,
        num_samples: int,
        providers: List[LLMProvider],
        locale: str = "Global (no region)",
        details: Optional[List[Dict]] = None,
        competitors: Optional[List[str]] = None,
    ) -> Dict:
        localized_query = self._build_query(query, locale, details)
        pinned = [c for c in (competitors or []) if c.strip()]   # competitors the user asked to see

        # Step 1: Query every provider concurrently (each runs num_samples queries in parallel).
        # A model that is down is skipped, so one outage doesn't lose the other models' answers.
        raw_results, alias_map = await asyncio.gather(
            self._ask_providers(providers, localized_query, num_samples),
            self.llm.resolve_aliases([brand, *pinned]),
        )
        raw_results, skipped_models = raw_results
        brand_aliases = alias_map.get(brand.lower(), [])

        # Step 2: Per-provider metrics
        provider_data: List[Dict] = []
        all_responses: List[str] = []

        for provider, responses in raw_results:
            mentions = [self.llm.extract_mentions(r, brand, brand_aliases) for r in responses]
            hits = [m for m in mentions if m["mentioned"]]
            mention_rate = len(hits) / len(responses)
            positions = [m["position"] for m in hits if m["position"] is not None]
            avg_pos = sum(positions) / len(positions) if positions else None

            provider_data.append({
                "provider_name": provider.name,
                "provider_label": provider.label,
                "provider_color": provider.color,
                "mention_rate": mention_rate,
                "avg_position": avg_pos,
                "visibility_score": self._score(mention_rate, avg_pos),
                "responses": responses,
            })
            all_responses.extend(responses)

        # Step 3: Aggregate metrics across all providers
        all_mentions = [self.llm.extract_mentions(r, brand, brand_aliases) for r in all_responses]
        total_hits = sum(1 for m in all_mentions if m["mentioned"])
        overall_mention_rate = total_hits / len(all_mentions) if all_mentions else 0.0
        all_positions = [m["position"] for m in all_mentions if m["mentioned"] and m["position"]]
        overall_avg_pos = sum(all_positions) / len(all_positions) if all_positions else None
        overall_visibility = self._score(overall_mention_rate, overall_avg_pos)

        # Step 4: Competitor extraction + sentiment + positioning (concurrent)
        competitor_names, sentiment, positioning = await asyncio.gather(
            self.llm.extract_competitors(all_responses, brand),
            self.llm.analyze_sentiment(all_responses, brand, brand_aliases),
            self.llm.analyze_brand_positioning(all_responses, brand, query, brand_aliases),
        )

        # Step 5: Score EVERY competitor the answers name, then rank by the numbers. (Cutting the list to the
        # extractor's first N names before scoring dropped lenders mentioned in many answers in favour of
        # ones mentioned once.) Aliases merge "Amex" with "American Express".
        # The user's own competitors come first: they are always shown (even if no answer mentions them),
        # under the name the user typed, and any AI-named duplicate of them merges into them.
        comp_alias_map = await self.llm.resolve_aliases([*pinned, *competitor_names])
        pinned_keys = {p.lower() for p in pinned}
        competitor_data: List[Dict] = []
        for members in self._rival_groups([*pinned, *competitor_names], comp_alias_map, brand, brand_aliases, 30):
            user_added = members[0].lower() in pinned_keys
            def answers_naming(n: str) -> int:
                return sum(1 for r in all_responses if self.llm.extract_mentions(r, n)["mentioned"])
            # Your name wins; otherwise the name the answers use most (first one on a tie).
            name = members[0] if user_added else max(members, key=answers_naming)
            group_names = {n for m in members for n in (m, *comp_alias_map.get(m.lower(), []))}
            aliases = [n for n in group_names if n.lower() != name.lower()]
            comp_mentions = [self.llm.extract_mentions(r, name, aliases) for r in all_responses]
            comp_hits = [m for m in comp_mentions if m["mentioned"]]
            if not comp_hits and not user_added:
                continue
            if not user_added and self._is_ordinary_word(name, all_responses):
                continue   # can't be measured reliably: its mentions would mostly be the ordinary word
            comp_rate = len(comp_hits) / len(all_responses)
            comp_pos = [m["position"] for m in comp_hits if m["position"] is not None]
            comp_avg = (sum(comp_pos) / len(comp_pos) if comp_pos else 5.0) if comp_hits else None
            competitor_data.append({
                "name": name,
                "mention_count": len(comp_hits),
                "avg_position": round(comp_avg, 1) if comp_avg is not None else None,
                "visibility_score": round(self._score(comp_rate, comp_avg), 1),
                "user_added": user_added,
            })

        competitor_data.sort(key=lambda x: x["visibility_score"], reverse=True)
        # Returned: every competitor the user asked for, plus the best of the rest (rank and total use all of them).
        user_rows = [c for c in competitor_data if c["user_added"]]
        other_rows = [c for c in competitor_data if not c["user_added"]][: max(0, 15 - len(user_rows))]
        shown_competitors = sorted(user_rows + other_rows, key=lambda x: x["visibility_score"], reverse=True)

        # Step 6: Brand rank
        rank: Optional[int] = None
        competitors_above: List[str] = []
        if overall_mention_rate > 0:
            better = [c for c in competitor_data if c["visibility_score"] > overall_visibility]
            rank = len(better) + 1
            competitors_above = [c["name"] for c in better[:5]]

        # Step 7: Recommendations (uses Claude via llm_service)
        recommendations = await self.llm.generate_recommendations({
            "brand": brand,
            "query": query,
            "mention_rate": overall_mention_rate,
            "avg_position": overall_avg_pos,
            "visibility_score": overall_visibility,
            "rank": rank,
            "competitors_above": competitors_above,
            "competitors_above_scores": [
                {"name": c["name"], "score": c["visibility_score"]}
                for c in competitor_data if c["visibility_score"] > overall_visibility
            ][:5],
            "sentiment_label": sentiment.get("label", "neutral"),
            "sentiment_score": sentiment.get("score", 0.0),
            "sentiment_context": sentiment.get("context", ""),
            "framing": positioning.get("framing", "not_mentioned"),
            "attributes": positioning.get("attributes", []),
            "context_summary": positioning.get("context_summary", ""),
            "representative_quotes": positioning.get("representative_quotes", []),
            "details_text": self._details_for_prompt(details),
        })

        # Step 8: Build provider result list (store all responses in full)
        provider_results = []
        for pd in provider_data:
            provider_results.append({
                "provider_name": pd["provider_name"],
                "provider_label": pd["provider_label"],
                "provider_color": pd["provider_color"],
                "mention_rate": round(pd["mention_rate"], 3),
                "avg_position": round(pd["avg_position"], 1) if pd["avg_position"] is not None else None,
                "visibility_score": round(pd["visibility_score"], 1),
                "responses": pd["responses"],
            })

        return {
            "query": query,
            "brand": brand,
            "locale": locale,
            "brand_aliases": brand_aliases,
            "details": details or [],
            "mention_rate": round(overall_mention_rate, 3),
            "avg_position": round(overall_avg_pos, 1) if overall_avg_pos is not None else None,
            "visibility_score": round(overall_visibility, 1),
            "rank_among_competitors": rank,
            "total_competitors": len(competitor_data),
            "competitors": shown_competitors,
            "sentiment_score": round(sentiment.get("score", 0.0), 2),
            "sentiment_label": sentiment.get("label", "neutral"),
            "sentiment_context": sentiment.get("context", ""),
            "brand_positioning": positioning,
            "provider_results": provider_results,
            "skipped_models": skipped_models,
            "recommendations": recommendations,
        }

    async def _ask_providers(self, providers: List[LLMProvider], query: str, num_samples: int):
        """Ask every provider `num_samples` times. Failed answers are dropped; a model with no
        answers at all is skipped and its label reported. Raises only if no model answered."""
        async def one(provider: LLMProvider):
            outcomes = await asyncio.gather(
                *[provider.query(query) for _ in range(num_samples)], return_exceptions=True
            )
            good = [o for o in outcomes if not isinstance(o, BaseException)]
            errors = [o for o in outcomes if isinstance(o, BaseException)]
            if errors:
                logger.warning("%s: %d of %d answers failed: %s", provider.name, len(errors), num_samples, errors[0])
            return provider, good, (errors[0] if errors and not good else None)

        outcomes = await asyncio.gather(*[one(p) for p in providers])
        answered = [(p, good) for p, good, _ in outcomes if good]
        if not answered:
            raise next(err for _, _, err in outcomes if err)
        return answered, [p.label for p, good, _ in outcomes if not good]

    async def simulate(
        self,
        query: str,
        brand: str,
        change_description: str,
        num_samples: int,
        providers: List[LLMProvider],
        locale: str = "Global (no region)",
        details: Optional[List[Dict]] = None,
    ) -> Dict:
        # Build the hypothetical query — inject the change context so providers respond
        # as if the change already happened. This is directional, not predictive.
        change_context = f"(For this response, assume that {brand} has {change_description}.)"
        localized_query = self._build_query(query, locale, details, assumption=change_context)

        # Step 1: Query every provider concurrently
        async def query_provider(provider: LLMProvider):
            responses = list(await asyncio.gather(
                *[provider.query(localized_query) for _ in range(num_samples)]
            ))
            return provider, responses

        raw_results, alias_map = await asyncio.gather(
            asyncio.gather(*[query_provider(p) for p in providers]),
            self.llm.resolve_aliases([brand]),
        )
        brand_aliases = alias_map.get(brand.lower(), [])

        # Step 2: Per-provider metrics
        provider_data: List[Dict] = []
        all_responses: List[str] = []

        for provider, responses in raw_results:
            mentions = [self.llm.extract_mentions(r, brand, brand_aliases) for r in responses]
            hits = [m for m in mentions if m["mentioned"]]
            mention_rate = len(hits) / num_samples
            positions = [m["position"] for m in hits if m["position"] is not None]
            avg_pos = sum(positions) / len(positions) if positions else None

            provider_data.append({
                "provider_name": provider.name,
                "provider_label": provider.label,
                "provider_color": provider.color,
                "mention_rate": mention_rate,
                "avg_position": avg_pos,
                "visibility_score": self._score(mention_rate, avg_pos),
                "responses": responses,
            })
            all_responses.extend(responses)

        # Step 3: Aggregate metrics across all providers
        all_mentions = [self.llm.extract_mentions(r, brand, brand_aliases) for r in all_responses]
        total_hits = sum(1 for m in all_mentions if m["mentioned"])
        overall_mention_rate = total_hits / len(all_mentions) if all_mentions else 0.0
        all_positions = [m["position"] for m in all_mentions if m["mentioned"] and m["position"]]
        overall_avg_pos = sum(all_positions) / len(all_positions) if all_positions else None
        overall_visibility = self._score(overall_mention_rate, overall_avg_pos)

        # Step 4: Positioning analysis only (skip competitors + sentiment — faster run)
        positioning = await self.llm.analyze_brand_positioning(all_responses, brand, query, brand_aliases)

        # Step 5: Build provider result list
        provider_results = []
        for pd in provider_data:
            provider_results.append({
                "provider_name": pd["provider_name"],
                "provider_label": pd["provider_label"],
                "provider_color": pd["provider_color"],
                "mention_rate": round(pd["mention_rate"], 3),
                "avg_position": round(pd["avg_position"], 1) if pd["avg_position"] is not None else None,
                "visibility_score": round(pd["visibility_score"], 1),
                "responses": pd["responses"],
            })

        return {
            "change_description": change_description,
            "visibility_score": round(overall_visibility, 1),
            "mention_rate": round(overall_mention_rate, 3),
            "avg_position": round(overall_avg_pos, 1) if overall_avg_pos is not None else None,
            "framing": positioning.get("framing", "not_mentioned"),
            "attributes": positioning.get("attributes", []),
            "context_summary": positioning.get("context_summary", ""),
            "representative_quotes": positioning.get("representative_quotes", []),
            "provider_results": provider_results,
        }

    async def opportunity_map(
        self,
        query: str,
        brand: str,
        locale: str = "Global (no region)",
        details: Optional[List[Dict]] = None,
        known_competitors: Optional[List[str]] = None,
    ) -> Dict:
        # Step 1: Generate 6 angle queries, and look up what names the brand and its known rivals go by
        dimensions, alias_map = await asyncio.gather(
            self.llm.generate_opportunity_dimensions(query, brand),
            self.llm.resolve_aliases([brand, *(known_competitors or [])]),
        )
        brand_aliases = alias_map.get(brand.lower(), [])
        brand_alias_set = {a.lower() for a in brand_aliases}
        if not dimensions:
            raise ValueError("Could not generate opportunity dimensions — try again.")

        # Step 2: Score each dimension with 2 Claude samples (runs all 12 queries concurrently)
        async def score_dimension(dim: Dict) -> Dict:
            angle = dim["angle_query"]
            localized = self._build_query(angle, locale, details)
            responses = list(await asyncio.gather(
                self.llm.query_about_category(localized),
                self.llm.query_about_category(localized),
            ))
            def score_for(name: str):
                mentions = [self.llm.extract_mentions(r, name, alias_map.get(name.lower())) for r in responses]
                hits = [m for m in mentions if m["mentioned"]]
                rate = len(hits) / len(responses)
                positions = [m["position"] for m in hits if m["position"] is not None]
                pos = sum(positions) / len(positions) if positions else None
                return self._score(rate, pos), rate, pos

            score, mention_rate, avg_pos = score_for(brand)

            # Who leads THIS angle? Rivals the models name in these answers plus the main
            # evaluation's rivals, all scored on the same responses (no extra queries).
            named_here = await self.llm.extract_competitors(responses, brand)
            brand_key = brand.lower()
            # Shortest names first, so "Saga Life Insurance" folds into "Saga" instead of
            # being counted as a second rival (scoring "Saga" already matches both).
            names = sorted({n.strip() for n in [*named_here, *(known_competitors or [])] if n.strip()},
                           key=lambda n: (len(n), n.lower()))
            candidates: List[str] = []
            for name in names:
                low = name.lower()
                if low in brand_key or brand_key in low or low in brand_alias_set:
                    continue
                if any(re.search(rf"\b{re.escape(c.lower())}\b", low) for c in candidates):
                    continue
                candidates.append(name)
            best = None  # (name, score, mention_rate)
            for name in candidates:
                c_score, c_rate, _ = score_for(name)
                if c_rate > 0 and (best is None or (c_score, c_rate) > (best[1], best[2])):
                    best = (name, c_score, c_rate)

            if score >= 55:
                signal = "strength"
            elif score >= 20:
                signal = "opportunity"
            else:
                signal = "gap"

            return {
                "dimension":      dim["dimension"],
                "angle_query":    dim["angle_query"],
                "visibility_score": round(score, 1),
                "mention_rate":   mention_rate,
                "avg_position":   round(avg_pos, 1) if avg_pos is not None else None,
                "signal":         signal,
                "competitor":     best[0] if best else None,
                "competitor_score": round(best[1], 1) if best else None,
            }

        results = list(await asyncio.gather(*[score_dimension(d) for d in dimensions]))
        signal_order = {"strength": 0, "opportunity": 1, "gap": 2}
        results.sort(key=lambda x: (signal_order.get(x["signal"], 3), -x["visibility_score"]))

        return {"brand": brand, "original_query": query, "dimensions": results}

    async def watchlist(
        self,
        query: str,
        brand: str,
        competitors: List[str],
        num_samples: int,
        providers: List[LLMProvider],
        locale: str = "Global (no region)",
        details: Optional[List[Dict]] = None,
    ) -> Dict:
        localized_query = self._build_query(query, locale, details)

        # Query all providers once — all brands share the same responses
        async def query_provider(provider: LLMProvider):
            return list(await asyncio.gather(
                *[provider.query(localized_query) for _ in range(num_samples)]
            ))

        clean_competitors = [c.strip() for c in competitors if c.strip()]
        # Names are matched as typed AND under their other names, so "AmEx" finds "American Express".
        provider_responses, alias_map = await asyncio.gather(
            asyncio.gather(*[query_provider(p) for p in providers]),
            self.llm.resolve_aliases([brand, *clean_competitors]),
        )
        all_responses = [r for responses in provider_responses for r in responses]

        # Score every brand concurrently — mentions are sync, positioning is async
        async def score_brand(name: str, is_brand: bool) -> Dict:
            aliases = alias_map.get(name.lower(), [])
            mentions = [self.llm.extract_mentions(r, name, aliases) for r in all_responses]
            hits = [m for m in mentions if m["mentioned"]]
            mention_rate = len(hits) / len(all_responses) if all_responses else 0.0
            positions = [m["position"] for m in hits if m["position"] is not None]
            avg_pos = sum(positions) / len(positions) if positions else None
            positioning = await self.llm.analyze_brand_positioning(all_responses, name, query, aliases)
            return {
                "name": name,
                "is_brand": is_brand,
                "visibility_score": round(self._score(mention_rate, avg_pos), 1),
                "mention_rate": round(mention_rate, 3),
                "avg_position": round(avg_pos, 1) if avg_pos is not None else None,
                "framing": positioning.get("framing", "not_mentioned"),
                "attributes": positioning.get("attributes", []),
                "aliases": aliases,
            }

        entries = list(await asyncio.gather(
            score_brand(brand, True),
            *[score_brand(c, False) for c in clean_competitors],
        ))
        entries.sort(key=lambda x: x["visibility_score"], reverse=True)

        return {"query": query, "brand": brand, "entries": entries}

    @staticmethod
    def _same_company(name_a: str, aliases_a: List[str], name_b: str, aliases_b: List[str]) -> bool:
        return bool({name_a.lower(), *(a.lower() for a in aliases_a)} & {name_b.lower(), *(a.lower() for a in aliases_b)})

    def _rival_groups(self, names: List[str], alias_map: Dict[str, List[str]], brand: str,
                      brand_aliases: List[str], limit: int) -> List[List[str]]:
        """Group names that are the same company ("Quicken Loans" / "Rocket Mortgage", "Amex" / "American
        Express") so each is scored once, with all its names counted. Drops the brand itself
        ("JPMorgan Chase" for Chase)."""
        groups: List[List[str]] = []
        for name in names:
            aliases = alias_map.get(name.lower(), [])
            if self._same_company(name, aliases, brand, brand_aliases):
                continue
            for group in groups:
                if any(self._same_company(name, aliases, m, alias_map.get(m.lower(), [])) for m in group):
                    group.append(name)
                    break
            else:
                if len(groups) < limit:
                    groups.append([name])
        return groups

    @staticmethod
    def _is_ordinary_word(name: str, texts: List[str]) -> bool:
        """True for a one-word name ("Rate", "Target") that the answers also use as plain lowercase text.
        Counting those would score every "interest rate" as a mention. A real brand name almost never
        shows up in lowercase, so this needs no dictionary."""
        words = re.findall(r"[A-Za-z0-9]+", name)
        if len(words) != 1 or not name[:1].isupper():
            return False   # several words, or a brand deliberately written lowercase (eToro, iPhone)
        plain = re.compile(r"(?<![A-Za-z0-9])" + re.escape(words[0].lower()) + r"(?![A-Za-z0-9])")
        return any(plain.search(t) for t in texts)

    @staticmethod
    def _clean_details(details: Optional[List[Dict]]) -> List[Dict]:
        cleaned = []
        for d in details or []:
            q = " ".join(str(d.get("question", "")).split())
            a = " ".join(str(d.get("answer", "")).split())
            if q and a:
                cleaned.append({"question": q, "answer": a})
        return cleaned

    @classmethod
    def _build_query(
        cls,
        query: str,
        locale: str,
        details: Optional[List[Dict]],
        assumption: str = "",
    ) -> str:
        """The exact prompt sent to every provider: query + optional assumption + region + user details."""
        parts = [query]
        if assumption:
            parts.append(assumption)
        if locale and locale != "Global (no region)":
            parts.append(f"(Answer from the perspective of someone based in {locale}.)")
        text = " ".join(parts)
        lines = [f"- {d['question']}: {d['answer']}" for d in cls._clean_details(details)]
        if lines:
            text += (
                "\n\nDetails to tailor your answer to (answer directly, "
                "without asking me follow-up questions):\n" + "\n".join(lines)
            )
        return text

    @classmethod
    def _details_for_prompt(cls, details: Optional[List[Dict]]) -> str:
        cleaned = cls._clean_details(details)
        if not cleaned:
            return ""
        return "\nSearcher context: " + "; ".join(f"{d['question']} {d['answer']}" for d in cleaned)

    def _score(self, mention_rate: float, avg_position: Optional[float]) -> float:
        """Composite visibility score 0–100.
        60 pts from mention rate, 40 pts from position (rank 1 = full, rank 10+ ≈ 0).
        """
        mention_component = mention_rate * 60.0
        position_component = 0.0
        if avg_position is not None and avg_position > 0:
            position_component = max(0.0, 40.0 * (1.0 - (avg_position - 1.0) / 9.0))
        return min(100.0, mention_component + position_component)
