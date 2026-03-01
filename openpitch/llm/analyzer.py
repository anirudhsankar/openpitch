"""
OpenPitch — LLM Match Analyzer

Uses LLMs (OpenAI, Anthropic, Google Gemini) to generate tactical analysis,
player ratings, and match reports from structured CV data.
"""

from __future__ import annotations

import json
import os
from typing import Any


SYSTEM_PROMPT = """You are OpenPitch AI — an expert football analyst with deep tactical knowledge.
You analyze match data from computer vision tracking systems to produce insightful, 
professional-grade match analysis for grassroots and local football tournaments.

Your analysis style:
- Be specific and data-driven — reference the numbers provided
- Use proper football terminology (pressing, counter-press, build-up play, etc.)
- Identify tactical patterns and key moments
- Be constructive, not just critical
- Make your analysis actionable — what can teams improve?

Format your analysis in clear markdown sections:
1. Match Overview
2. Tactical Analysis (per team)
3. Key Moments & Turning Points
4. Player Highlights (if individual data available)
5. Coaching Recommendations (per team)
"""


ANALYSIS_PROMPT_TEMPLATE = """Analyze the following match data from our computer vision tracking system:

## Match Statistics

```json
{match_data}
```

## Additional Context
{context}

Please provide a comprehensive match analysis including:
1. **Match Overview** — Overall narrative of how the game played out
2. **Team Analysis** — Tactical assessment of each team's play style, strengths, and weaknesses
3. **Possession Analysis** — What the possession stats tell us about the game
4. **Key Observations** — Notable patterns or tactical elements
5. **Coaching Recommendations** — Specific, actionable improvements for each team

Be specific, reference the data, and make your analysis insightful and useful for local coaches.
"""


class MatchAnalyzer:
    """
    LLM-powered match analysis engine.

    Supports multiple LLM providers:
    - OpenAI (GPT-4o, GPT-4-turbo)
    - Anthropic (Claude 3.5 Sonnet)
    - Google (Gemini 2.0 Flash/Pro)

    Provider is auto-detected from available API keys in environment variables.
    """

    def __init__(
        self,
        provider: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
    ):
        self.provider = provider or self._detect_provider()
        self.model = model or self._default_model()
        self.api_key = api_key
        self._client = None

    def _detect_provider(self) -> str:
        """Auto-detect LLM provider from environment variables."""
        if os.environ.get("OPENAI_API_KEY"):
            return "openai"
        elif os.environ.get("ANTHROPIC_API_KEY"):
            return "anthropic"
        elif os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY"):
            return "google"
        else:
            raise RuntimeError(
                "No LLM API key found in environment variables.\n"
                "Set one of: OPENAI_API_KEY, ANTHROPIC_API_KEY, or GOOGLE_API_KEY\n"
                "Example: export OPENAI_API_KEY='sk-...'"
            )

    def _default_model(self) -> str:
        """Default model for each provider."""
        return {
            "openai": "gpt-4o",
            "anthropic": "claude-sonnet-4-20250514",
            "google": "gemini-2.0-flash",
        }.get(self.provider, "gpt-4o")

    def _get_client(self):
        """Lazy-initialize the LLM client."""
        if self._client is not None:
            return self._client

        if self.provider == "openai":
            from openai import OpenAI

            self._client = OpenAI(api_key=self.api_key)
        elif self.provider == "anthropic":
            import anthropic

            self._client = anthropic.Anthropic(api_key=self.api_key)
        elif self.provider == "google":
            import google.generativeai as genai

            api_key = self.api_key or os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
            genai.configure(api_key=api_key)
            self._client = genai.GenerativeModel(self.model)
        else:
            raise ValueError(f"Unknown LLM provider: {self.provider}")

        return self._client

    def analyze(
        self,
        match_data: dict,
        context: str = "Local turf tournament match.",
    ) -> str:
        """
        Generate tactical analysis from match statistics.

        Args:
            match_data: Dictionary of match statistics from the analytics engine
            context: Additional context about the match

        Returns:
            Markdown-formatted match analysis report
        """
        prompt = ANALYSIS_PROMPT_TEMPLATE.format(
            match_data=json.dumps(match_data, indent=2),
            context=context,
        )

        client = self._get_client()

        if self.provider == "openai":
            response = client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.7,
                max_tokens=4000,
            )
            return response.choices[0].message.content

        elif self.provider == "anthropic":
            response = client.messages.create(
                model=self.model,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.7,
                max_tokens=4000,
            )
            return response.content[0].text

        elif self.provider == "google":
            response = client.generate_content(
                f"{SYSTEM_PROMPT}\n\n{prompt}",
                generation_config={"temperature": 0.7, "max_output_tokens": 4000},
            )
            return response.text

        else:
            raise ValueError(f"Unknown provider: {self.provider}")

    def analyze_live_event(self, event: dict, context_buffer: dict) -> str:
        """
        Generate quick commentary for a live event (goal, shot, etc.).

        Args:
            event: Event data (type, time, players involved)
            context_buffer: Rolling match context

        Returns:
            Short commentary string
        """
        prompt = (
            f"Generate a brief, exciting 2-3 sentence football commentary for this event:\n"
            f"Event: {json.dumps(event)}\n"
            f"Match context: {json.dumps(context_buffer)}\n"
            f"Be vivid and specific. Sound like a professional football analyst."
        )

        client = self._get_client()

        if self.provider == "openai":
            response = client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.8,
                max_tokens=200,
            )
            return response.choices[0].message.content

        elif self.provider == "anthropic":
            response = client.messages.create(
                model=self.model,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.8,
                max_tokens=200,
            )
            return response.content[0].text

        elif self.provider == "google":
            response = client.generate_content(
                f"{SYSTEM_PROMPT}\n\n{prompt}",
                generation_config={"temperature": 0.8, "max_output_tokens": 200},
            )
            return response.text

        return ""
