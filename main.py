import argparse
import asyncio
import logging
import re
from datetime import datetime, timezone
from typing import Literal

import dotenv

# Runtime helpers (env validation, banners, dependency-warning suppression).
from bot_helpers import (
    check_environment,
    print_run_summary_banner,
    print_startup_banner,
    silence_noisy_dependencies,
)

silence_noisy_dependencies()

from forecasting_tools import (
    AskNewsSearcher,
    BinaryQuestion,
    ForecastBot,
    GeneralLlm,
    MetaculusClient,
    MetaculusQuestion,
    MultipleChoiceQuestion,
    NumericDistribution,
    NumericQuestion,
    DateQuestion,
    DatePercentile,
    Percentile,
    ConditionalQuestion,
    ConditionalPrediction,
    PredictionTypes,
    PredictionAffirmed,
    BinaryPrediction,
    PredictedOptionList,
    ReasonedPrediction,
    SmartSearcher,
    clean_indents,
    structure_output,
)
from integrations.keenable_searcher import KeenableSearcher
from uncelim_quant_osint import (
    build_uncelim_research_dossier,
    parse_percentiles_robust,
)

dotenv.load_dotenv()
logger = logging.getLogger(__name__)


class FallTemplateBot2026(ForecastBot):
    """
    UncelimAll-MetacBot v2 for the Fall 2026 FutureEval Bot Tournament & MiniBench.

    Upgrades over standard template:
    1. Real-time UncelimAll Quant + OSINT dossier (Yahoo Finance OHLCV + 10,000-path
       drift-shrunk bootstrap Monte Carlo, official FRED macro series, Polymarket
       live prediction-market odds, and 14-day Google News / Tavily OSINT).
    2. Superforecaster Outside-View -> Inside-View -> Premortem prompting discipline.
    3. 3-pass median ensemble (`predictions_per_research_report=3`) with DeepSeek
       reasoning engine.
    4. Tightened binary tail clipping [0.02, 0.98] and deterministic regex recovery
       for numeric & binary forecasts so parser glitches never drop a question.
    """

    _max_concurrent_questions = 2
    _concurrency_limiter = asyncio.Semaphore(_max_concurrent_questions)
    _structure_output_validation_samples = 2

    ##################################### RESEARCH #####################################

    async def run_research(self, question: MetaculusQuestion) -> str:
        async with self._concurrency_limiter:
            # 1. Fetch live quantitative, market, and news OSINT dossier (stdlib, zero extra deps)
            live_dossier = ""
            try:
                live_dossier = await asyncio.to_thread(
                    build_uncelim_research_dossier,
                    question.question_text,
                    question.background_info or "",
                    question.resolution_criteria or "",
                )
            except Exception as exc:
                logger.warning(
                    f"UncelimAll live OSINT fetch failed for {question.page_url}: {exc}"
                )

            # 2. Optional external search provider if explicitly configured
            extra_research = ""
            researcher = self.get_llm("researcher")
            if (
                researcher == "asknews/news-summaries"
                or researcher == "asknews/deep-research/low-depth"
                or researcher == "asknews/deep-research/medium-depth"
                or researcher == "asknews/deep-research/high-depth"
            ):
                extra_research = await AskNewsSearcher().call_preconfigured_version(
                    researcher, self._get_research_prompt(question, researcher)
                )
            elif isinstance(researcher, str) and researcher.startswith("smart-searcher"):
                model_name = researcher.removeprefix("smart-searcher/")
                searcher = SmartSearcher(
                    model=model_name,
                    temperature=0,
                    num_searches_to_run=2,
                    num_sites_per_search=10,
                    use_advanced_filters=False,
                )
                extra_research = await searcher.invoke(
                    self._get_research_prompt(question, researcher)
                )
            elif researcher == "keenable":
                extra_research = await KeenableSearcher().invoke(question.question_text)

            combined_raw = "\n\n".join(
                part for part in (live_dossier, extra_research) if part.strip()
            )

            # 3. Synthesize a concise Superforecaster Intelligence Brief while preserving raw numbers verbatim
            synthesis = ""
            try:
                brief_prompt = clean_indents(
                    f"""
                    You are the Chief Intelligence Analyst for a tournament-winning superforecaster.
                    Synthesize the LIVE OSINT & QUANTITATIVE DOSSIER below into a concise, high-signal intelligence brief.

                    STRICT RULES:
                    - Preserve EVERY live Yahoo Finance price, FRED official value, Monte Carlo percentile (P10..P90), Polymarket implied probability, and news date VERBATIM. Never alter or round away provided numbers.
                    - Never invent statistics or events not present in the dossier or well-established pre-cutoff baseline facts.
                    - Clearly separate: (1) Live Quantitative / Market Anchors, (2) Verified Recent Developments & Upcoming Catalysts, (3) Key Uncertainties & Resolution Edge Cases.
                    - Do NOT give a final probability forecast yourself.

                    Today's UTC date: {datetime.now(timezone.utc).strftime("%Y-%m-%d")}

                    Question:
                    {question.question_text}

                    Resolution Criteria:
                    {question.resolution_criteria}

                    Fine Print:
                    {question.fine_print}

                    LIVE DOSSIER:
                    {combined_raw if combined_raw else "No live external data retrieved."}
                    """
                )
                synthesis = await self.get_llm("summarizer", "llm").invoke(brief_prompt)
            except Exception as exc:
                logger.warning(
                    f"Research synthesis failed for {question.page_url}, falling back to raw dossier: {exc}"
                )

            if synthesis and live_dossier:
                research = (
                    f"### EXECUTIVE INTELLIGENCE BRIEF\n{synthesis.strip()}\n\n"
                    f"### VERBATIM LIVE QUANTITATIVE & OSINT DATA\n{live_dossier}"
                )
            else:
                research = synthesis or combined_raw

            logger.info(f"Found Research for URL {question.page_url}:\n{research}")
            return research

    @staticmethod
    def _get_research_prompt(
        question: MetaculusQuestion, researcher: str | GeneralLlm
    ) -> str:
        if GeneralLlm.to_model_name(researcher) == "asknews/news-summaries":
            return question.question_text

        prompt = clean_indents(
            f"""
            You are an assistant to a superforecaster.
            The superforecaster will give you a question they intend to forecast on.
            To be a great assistant, you generate a concise but detailed rundown of the most relevant news, including if the question would resolve Yes or No based on current information.
            You do not produce forecasts yourself.

            Question:
            {question.question_text}

            This question's outcome will be determined by the specific criteria below:
            {question.resolution_criteria}

            {question.fine_print}
            """
        )
        return prompt

    ##################################### BINARY QUESTIONS #####################################

    async def _run_forecast_on_binary(
        self, question: BinaryQuestion, research: str
    ) -> ReasonedPrediction[float]:
        prompt = clean_indents(
            f"""
            You are a top-1% Metaculus superforecaster competing in the Fall 2026 FutureEval tournament under strict proper scoring (log score).

            Question:
            {question.question_text}

            Question background:
            {question.background_info}

            Resolution criteria (not yet satisfied unless clearly proven otherwise):
            {question.resolution_criteria}

            {question.fine_print}

            Live Research & Quantitative Intelligence Dossier:
            {research}

            Today is {datetime.now(timezone.utc).strftime("%Y-%m-%d")}.

            Follow strict Superforecaster discipline before giving your final number:
            (a) Time horizon remaining and exact resolution mechanics/edge cases.
            (b) OUTSIDE VIEW (Base Rate / Anchor): Start from the historical base rate, Polymarket odds, FRED data, or Monte Carlo probability in the dossier if present. Anchor heavily on hard market/quantitative data before making adjustments.
            (c) INSIDE VIEW (Status Quo & Live News): What happens if nothing changes, and how much (if at all) do verified recent news developments shift the base rate?
            (d) YES scenario vs NO scenario (brief, concrete pathways).
            (e) PREMORTEM & CALIBRATION CHECK: Imagine you are wrong — what surprise or mean-reversion caused it? Avoid overconfidence (rarely go below 3% or above 97% unless near-certain).

            {self._get_conditional_disclaimer_if_necessary(question)}

            The last line you write MUST be strictly formatted as:
            Probability: ZZ%
            (where ZZ is an integer or one-decimal number between 2 and 98).
            """
        )

        return await self._binary_prompt_to_forecast(question, prompt)

    async def _binary_prompt_to_forecast(
        self,
        question: BinaryQuestion,
        prompt: str,
    ) -> ReasonedPrediction[float]:
        reasoning = await self.get_llm("default", "llm").invoke(prompt)
        logger.info(f"Reasoning for URL {question.page_url}: {reasoning}")
        parsing_instructions = clean_indents(
            f"""
            The text given to you is trying to give a probability forecast for a binary question.
            {self._create_resolved_question_parsing_message()}
            """
        )
        raw_prob: float | None = None
        try:
            binary_prediction: BinaryPrediction = await structure_output(
                reasoning,
                BinaryPrediction,
                model=self.get_llm("parser", "llm"),
                num_validation_samples=self._structure_output_validation_samples,
                additional_instructions=parsing_instructions,
            )
            raw_prob = binary_prediction.prediction_in_decimal
        except Exception as exc:
            logger.warning(
                f"Binary structure_output failed for {question.page_url}: {exc}. Trying regex fallback."
            )
            matches = re.findall(
                r"Probability\s*[:=]\s*(\d+(?:\.\d+)?)\s*%", reasoning, re.IGNORECASE
            )
            if matches:
                raw_prob = float(matches[-1]) / 100.0
            else:
                raise

        decimal_pred = max(0.02, min(0.98, raw_prob))

        logger.info(
            f"Forecasted URL {question.page_url} with prediction: {decimal_pred}."
        )
        return ReasonedPrediction(prediction_value=decimal_pred, reasoning=reasoning)

    ##################################### MULTIPLE CHOICE QUESTIONS #####################################

    async def _run_forecast_on_multiple_choice(
        self, question: MultipleChoiceQuestion, research: str
    ) -> ReasonedPrediction[PredictedOptionList]:
        prompt = clean_indents(
            f"""
            You are a top-1% Metaculus superforecaster competing in the Fall 2026 FutureEval tournament under strict log-score evaluation.

            Question:
            {question.question_text}

            The options are: {question.options}

            Background:
            {question.background_info}

            {question.resolution_criteria}

            {question.fine_print}

            Live Research & Quantitative Intelligence Dossier:
            {research}

            Today is {datetime.now(timezone.utc).strftime("%Y-%m-%d")}.

            Follow strict Superforecaster discipline before answering:
            (a) Time left until the outcome is known and exact resolution rules.
            (b) OUTSIDE VIEW: Anchor on live Polymarket odds, quantitative benchmarks, or historical base rates across the options if provided in the dossier.
            (c) INSIDE VIEW & STATUS QUO: What happens if current trends or status quo hold, and what recent news shifts probabilities between options?
            (d) PREMORTEM: Describe a plausible upset scenario so you do not assign dangerously tiny probabilities (0% or 1%) to live contenders. Ensure probabilities sum to 100%.

            {self._get_conditional_disclaimer_if_necessary(question)}

            The last thing you write is your final probabilities for the N options in this EXACT order {question.options} as:
            Option_A: Probability_A%
            Option_B: Probability_B%
            ...
            Option_N: Probability_N%
            """
        )
        return await self._multiple_choice_prompt_to_forecast(question, prompt)

    async def _multiple_choice_prompt_to_forecast(
        self,
        question: MultipleChoiceQuestion,
        prompt: str,
    ) -> ReasonedPrediction[PredictedOptionList]:
        parsing_instructions = clean_indents(
            f"""
            Make sure that all option names are one of the following:
            {question.options}

            The text you are parsing may prepend these options with some variation of "Option" which you should remove if not part of the option names I just gave you.
            Additionally, you may sometimes need to parse a 0% probability. Please do not skip options with 0% but rather make it an entry in your final list with 0% probability.
            {self._create_resolved_question_parsing_message()}
            """
        )
        reasoning = await self.get_llm("default", "llm").invoke(prompt)
        logger.info(f"Reasoning for URL {question.page_url}: {reasoning}")
        predicted_option_list: PredictedOptionList = await structure_output(
            text_to_structure=reasoning,
            output_type=PredictedOptionList,
            model=self.get_llm("parser", "llm"),
            num_validation_samples=self._structure_output_validation_samples,
            additional_instructions=parsing_instructions,
        )

        logger.info(
            f"Forecasted URL {question.page_url} with prediction: {predicted_option_list}."
        )
        return ReasonedPrediction(
            prediction_value=predicted_option_list, reasoning=reasoning
        )

    ##################################### NUMERIC QUESTIONS #####################################

    async def _run_forecast_on_numeric(
        self, question: NumericQuestion, research: str
    ) -> ReasonedPrediction[NumericDistribution]:
        upper_bound_message, lower_bound_message = (
            self._create_upper_and_lower_bound_messages(question)
        )
        prompt = clean_indents(
            f"""
            You are a top-1% quantitative superforecaster competing in the Fall 2026 FutureEval tournament. Numeric/continuous distributions are heavily weighted — proper tail calibration (P10 to P90 width) is critical under log scoring.

            Question:
            {question.question_text}

            Background:
            {question.background_info}

            {question.resolution_criteria}

            {question.fine_print}

            Units for answer: {question.unit_of_measure if question.unit_of_measure else "Not stated (please infer carefully from resolution criteria)"}

            Live Research & Quantitative Intelligence Dossier:
            {research}

            Today is {datetime.now(timezone.utc).strftime("%Y-%m-%d")}.

            {lower_bound_message}
            {upper_bound_message}

            CRITICAL FORMATTING INSTRUCTIONS:
            - Match the exact requested units (e.g., percentage points vs decimals, billions vs raw dollars, index points).
            - Never use scientific notation.
            - Values MUST be STRICTLY increasing from Percentile 10 to Percentile 90 (P10 < P20 < P40 < P60 < P80 < P90). Never repeat the same number on two percentiles.
            - If closed lower/upper bounds apply, keep ALL percentiles strictly inside the allowed bounds.

            Before writing your final percentiles, analyze:
            (a) Time left until resolution and exact measurement formula (e.g. closing price vs intraday high vs percentage spread).
            (b) OUTSIDE VIEW & QUANTITATIVE ANCHOR: If the dossier includes a Yahoo Finance / FRED Bootstrap Monte Carlo table (P10..P90), treat those percentiles as your primary empirical starting distribution! Verify unit alignment before adjusting.
            (c) INSIDE VIEW: Adjust center or skew modestly ONLY where concrete upcoming catalysts (earnings, FOMC, macro prints, news) justify departing from the empirical distribution.
            (d) PREMORTEM FOR TAILS: Describe a realistic surprise low outcome and a realistic surprise high outcome. Good forecasters keep wide, fat-tailed 90/10 intervals to avoid catastrophic log-score penalties.

            {self._get_conditional_disclaimer_if_necessary(question)}

            The last thing you write MUST be strictly formatted as (plain numbers only, no extra text after each number):
            Percentile 10: XX
            Percentile 20: XX
            Percentile 40: XX
            Percentile 60: XX
            Percentile 80: XX
            Percentile 90: XX
            """
        )
        return await self._numeric_prompt_to_forecast(question, prompt)

    async def _numeric_prompt_to_forecast(
        self,
        question: NumericQuestion,
        prompt: str,
    ) -> ReasonedPrediction[NumericDistribution]:
        reasoning = await self.get_llm("default", "llm").invoke(prompt)
        logger.info(f"Reasoning for URL {question.page_url}: {reasoning}")
        parsing_instructions = clean_indents(
            f"""
            The text given to you is trying to give a forecast distribution for a numeric question.
            - This text is trying to answer the numeric question: "{question.question_text}".
            {self._create_single_distribution_parsing_message(question)}
            {self._create_resolved_question_parsing_message()}
            - When parsing the text, please make sure to give the values (the ones assigned to percentiles) in terms of the correct units.
            - The units for the forecast are: {question.unit_of_measure}
            - Your work will be shown publicly with these units stated verbatim after the numbers your parse.
            - As an example, someone else guessed that the answer will be between {question.lower_bound} {question.unit_of_measure} and {question.upper_bound} {question.unit_of_measure}, so the numbers parsed from an answer like this would be verbatim "{question.lower_bound}" and "{question.upper_bound}".
            - If the answer doesn't give the answer in the correct units, you should parse it in the right units. For instance if the answer gives numbers as $500,000,000 and units are "B $" then you should parse the answer as 0.5 (since $500,000,000 is $0.5 billion).
            - If percentiles are not explicitly given (e.g. only a single value is given) please don't return a parsed output, but rather indicate that the answer is not explicitly given in the text.
            - Turn any values that are in scientific notation into regular numbers.
            """
        )
        prediction: NumericDistribution | None = None
        try:
            percentile_list: list[Percentile] = await structure_output(
                reasoning,
                list[Percentile],
                model=self.get_llm("parser", "llm"),
                additional_instructions=parsing_instructions,
                num_validation_samples=self._structure_output_validation_samples,
            )
            prediction = NumericDistribution.from_question(percentile_list, question)
        except Exception as exc:
            logger.warning(
                f"Primary numeric parser failed for {question.page_url}: {exc}. "
                "Activating UncelimAll deterministic percentile recovery."
            )
            recovered = parse_percentiles_robust(
                reasoning,
                lower_bound=question.lower_bound,
                upper_bound=question.upper_bound,
                open_lower_bound=question.open_lower_bound,
                open_upper_bound=question.open_upper_bound,
            )
            if not recovered:
                raise
            fallback_list = [
                Percentile(percentile=p_dec, value=val) for p_dec, val in recovered
            ]
            prediction = NumericDistribution.from_question(fallback_list, question)

        logger.info(
            f"Forecasted URL {question.page_url} with prediction: {prediction.declared_percentiles}."
        )
        return ReasonedPrediction(prediction_value=prediction, reasoning=reasoning)

    ##################################### DATE QUESTIONS #####################################

    async def _run_forecast_on_date(
        self, question: DateQuestion, research: str
    ) -> ReasonedPrediction[NumericDistribution]:
        upper_bound_message, lower_bound_message = (
            self._create_upper_and_lower_bound_messages(question)
        )
        prompt = clean_indents(
            f"""
            You are a top-1% Metaculus superforecaster competing in the Fall 2026 FutureEval tournament.

            Question:
            {question.question_text}

            Background:
            {question.background_info}

            {question.resolution_criteria}

            {question.fine_print}

            Live Research & Quantitative Intelligence Dossier:
            {research}

            Today is {datetime.now(timezone.utc).strftime("%Y-%m-%d")}.

            {lower_bound_message}
            {upper_bound_message}

            Formatting Instructions:
            - This is a date question, and as such, the answer must be expressed in terms of dates.
            - The dates must be written in the format of YYYY-MM-DD. If hours matter, please append the date with the hour in UTC and military time: YYYY-MM-DDTHH:MM:SSZ. No other formatting is allowed.
            - Always start with a lower date chronologically and then increase from there.
            - Do NOT forget this. The dates must be written in chronological order starting at the earliest time at percentile 10 and increasing from there.

            Before answering you write:
            (a) The time left until the outcome to the question is known.
            (b) The outcome if nothing changed.
            (c) The outcome if the current trend continued.
            (d) The expectations of experts and markets.
            (e) A brief description of an unexpected scenario that results in a low (earlier) outcome.
            (f) A brief description of an unexpected scenario that results in a high (later) outcome.

            {self._get_conditional_disclaimer_if_necessary(question)}
            You remind yourself that good forecasters are humble and set wide 90/10 confidence intervals to account for unknown unknowns.

            The last thing you write is your final answer as:
            Percentile 10: YYYY-MM-DD
            Percentile 20: YYYY-MM-DD
            Percentile 40: YYYY-MM-DD
            Percentile 60: YYYY-MM-DD
            Percentile 80: YYYY-MM-DD
            Percentile 90: YYYY-MM-DD
            """
        )
        forecast = await self._date_prompt_to_forecast(question, prompt)
        return forecast

    async def _date_prompt_to_forecast(
        self,
        question: DateQuestion,
        prompt: str,
    ) -> ReasonedPrediction[NumericDistribution]:
        reasoning = await self.get_llm("default", "llm").invoke(prompt)
        logger.info(f"Reasoning for URL {question.page_url}: {reasoning}")
        parsing_instructions = clean_indents(
            f"""
            The text given to you is trying to give a forecast distribution for a date question.
            - This text is trying to answer the question: "{question.question_text}".
            {self._create_single_distribution_parsing_message(question)}
            {self._create_resolved_question_parsing_message()}
            - As an example, someone else guessed that the answer will be between {question.lower_bound} and {question.upper_bound}, so the numbers parsed from an answer like this would be verbatim "{question.lower_bound}" and "{question.upper_bound}".
            - The output is given as dates/times please format it into a valid datetime parsable string. Assume midnight UTC if no hour is given.
            - If percentiles are not explicitly given (e.g. only a single value is given) please don't return a parsed output, but rather indicate that the answer is not explicitly given in the text.
            """
        )
        date_percentile_list: list[DatePercentile] = await structure_output(
            reasoning,
            list[DatePercentile],
            model=self.get_llm("parser", "llm"),
            additional_instructions=parsing_instructions,
            num_validation_samples=self._structure_output_validation_samples,
        )

        percentile_list = [
            Percentile(
                percentile=percentile.percentile,
                value=percentile.value.timestamp(),
            )
            for percentile in date_percentile_list
        ]
        prediction = NumericDistribution.from_question(percentile_list, question)
        logger.info(
            f"Forecasted URL {question.page_url} with prediction: {prediction.declared_percentiles}."
        )
        return ReasonedPrediction(prediction_value=prediction, reasoning=reasoning)

    def _create_resolved_question_parsing_message(self) -> str:
        return "- If the text concludes that the question has already resolved *in the past* (i.e. it treats the question as decided rather than something to forecast), please DO NOT return a parsed output, even if a final forecast is also given. Instead indicate that the answer is not explicitly given in the text.\n"

    def _create_single_distribution_parsing_message(
        self, question: NumericQuestion | DateQuestion
    ) -> str:
        message = (
            "- The text may contain multiple percentile distributions (e.g. forecasts for several related questions/entities, or intermediate drafts before a final answer). You must return exactly ONE distribution: the single final distribution that answers the question stated above.\n"
            "- Never merge or concatenate percentile lists that refer to different entities, options, or scenarios. Each percentile should appear at most once in your output.\n"
            "- If there are multiple final distributions and you cannot tell which one answers the question stated above, do not guess or combine them. Instead indicate that the answer is not explicitly given in the text."
        )
        if question.group_question_option is not None:
            message += (
                f'\n- This question is specifically about "{question.group_question_option}" (one subquestion within a group of related questions). '
                f'If the text gives distributions for multiple subjects, return only the distribution for "{question.group_question_option}".'
            )
        return message

    def _create_upper_and_lower_bound_messages(
        self, question: NumericQuestion | DateQuestion
    ) -> tuple[str, str]:
        if isinstance(question, NumericQuestion):
            if question.nominal_upper_bound is not None:
                upper_bound_number = question.nominal_upper_bound
            else:
                upper_bound_number = question.upper_bound
            if question.nominal_lower_bound is not None:
                lower_bound_number = question.nominal_lower_bound
            else:
                lower_bound_number = question.lower_bound
            unit_of_measure = question.unit_of_measure
        elif isinstance(question, DateQuestion):
            upper_bound_number = question.upper_bound.date().isoformat()
            lower_bound_number = question.lower_bound.date().isoformat()
            unit_of_measure = ""
        else:
            raise ValueError()

        if question.open_upper_bound:
            upper_bound_message = f"The question creator thinks the number is likely not higher than {upper_bound_number} {unit_of_measure}."
        else:
            upper_bound_message = f"The outcome can not be higher than {upper_bound_number} {unit_of_measure}."

        if question.open_lower_bound:
            lower_bound_message = f"The question creator thinks the number is likely not lower than {lower_bound_number} {unit_of_measure}."
        else:
            lower_bound_message = f"The outcome can not be lower than {lower_bound_number} {unit_of_measure}."
        return upper_bound_message, lower_bound_message

    ##################################### CONDITIONAL QUESTIONS #####################################

    async def _run_forecast_on_conditional(
        self, question: ConditionalQuestion, research: str
    ) -> ReasonedPrediction[ConditionalPrediction]:
        parent_info, full_research = await self._get_question_prediction_info(
            question.parent, research, "parent"
        )
        child_info, full_research = await self._get_question_prediction_info(
            question.child, research, "child"
        )
        yes_info, full_research = await self._get_question_prediction_info(
            question.question_yes, full_research, "yes"
        )
        no_info, full_research = await self._get_question_prediction_info(
            question.question_no, full_research, "no"
        )
        full_reasoning = clean_indents(
            f"""
            ## Parent Question Reasoning
            {parent_info.reasoning}
            ## Child Question Reasoning
            {child_info.reasoning}
            ## Yes Question Reasoning
            {yes_info.reasoning}
            ## No Question Reasoning
            {no_info.reasoning}
        """
        )
        full_prediction = ConditionalPrediction(
            parent=parent_info.prediction_value,  # type: ignore
            child=child_info.prediction_value,  # type: ignore
            prediction_yes=yes_info.prediction_value,  # type: ignore
            prediction_no=no_info.prediction_value,  # type: ignore
        )
        return ReasonedPrediction(
            reasoning=full_reasoning, prediction_value=full_prediction
        )

    async def _get_question_prediction_info(
        self, question: MetaculusQuestion, research: str, question_type: str
    ) -> tuple[ReasonedPrediction[PredictionTypes | PredictionAffirmed], str]:
        from forecasting_tools.data_models.data_organizer import DataOrganizer

        previous_forecasts = question.previous_forecasts
        if (
            question_type in ["parent", "child"]
            and previous_forecasts
            and question_type not in self.force_reforecast_in_conditional
        ):
            previous_forecast = previous_forecasts[-1]
            current_utc_time = datetime.now(timezone.utc)
            if (
                previous_forecast.timestamp_end is None
                or previous_forecast.timestamp_end > current_utc_time
            ):
                pretty_value = DataOrganizer.get_readable_prediction(previous_forecast)  # type: ignore
                prediction = ReasonedPrediction(
                    prediction_value=PredictionAffirmed(),
                    reasoning=f"Already existing forecast reaffirmed at {pretty_value}.",
                )
                return (prediction, research)  # type: ignore
        info = await self._make_prediction(question, research)
        full_research = self._add_reasoning_to_research(research, info, question_type)
        return info, full_research  # type: ignore

    def _add_reasoning_to_research(
        self,
        research: str,
        reasoning: ReasonedPrediction[PredictionTypes],
        question_type: str,
    ) -> str:
        from forecasting_tools.data_models.data_organizer import DataOrganizer

        question_type = question_type.title()
        return clean_indents(
            f"""
            {research}
            ---
            ## {question_type} Question Information
            You have previously forecasted the {question_type} Question to the value: {DataOrganizer.get_readable_prediction(reasoning.prediction_value)}
            This is relevant information for your current forecast, but it is NOT your current forecast, but previous forecasting information that is relevant to your current forecast.
            The reasoning for the {question_type} Question was as such:
            ```
            {reasoning.reasoning}
            ```
            This is absolutely essential: do NOT use this reasoning to re-forecast the {question_type} question.
            """
        )

    def _get_conditional_disclaimer_if_necessary(
        self, question: MetaculusQuestion
    ) -> str:
        if question.conditional_type not in ["yes", "no"]:
            return ""
        return clean_indents(
            """
            As you are given a conditional question with a parent and child, you are to only forecast the **CHILD** question, given the parent question's resolution.
            You never re-forecast the parent question under any circumstances, but you use probabilistic reasoning, strongly considering the parent question's resolution, to forecast the child question.
            """
        )


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    parser = argparse.ArgumentParser(description="Run the UncelimAll-MetacBot v2 forecasting bot")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["tournament", "metaculus_cup", "test_questions"],
        default="tournament",
        help="What to forecast on (default: tournament)",
    )
    args = parser.parse_args()
    run_mode: Literal["tournament", "metaculus_cup", "test_questions"] = args.mode

    check_environment(strict=True)
    publish_to_metaculus = True
    print_startup_banner(run_mode, will_publish=publish_to_metaculus)

    # UncelimAll-MetacBot v2:
    # - 3-pass median ensemble (`predictions_per_research_report=3`)
    # - DeepSeek Reasoner (R1/V3.2-thinking) for final forecasting passes
    # - DeepSeek Chat for fast OSINT synthesis & structured parsing
    template_bot = FallTemplateBot2026(
        research_reports_per_question=1,
        predictions_per_research_report=3,
        use_research_summary_to_forecast=False,
        publish_reports_to_metaculus=publish_to_metaculus,
        folder_to_save_reports_to=None,
        skip_previously_forecasted_questions=True,
        extra_metadata_in_explanation=True,
        llms={
            "default": GeneralLlm(
                model="deepseek/deepseek-reasoner",
                timeout=120,
                allowed_tries=3,
            ),
            "summarizer": GeneralLlm(
                model="deepseek/deepseek-chat",
                temperature=0.15,
                timeout=60,
                allowed_tries=3,
            ),
            "researcher": GeneralLlm(
                model="deepseek/deepseek-chat",
                temperature=0.2,
                timeout=60,
                allowed_tries=3,
            ),
            "parser": GeneralLlm(
                model="deepseek/deepseek-chat",
                temperature=0.1,
                timeout=60,
                allowed_tries=3,
            ),
        },
    )

    TOURNAMENT_URLS = {
        "tournament": "https://www.metaculus.com/tournament/fall-futureeval-2026/",
        "metaculus_cup": "https://www.metaculus.com/tournament/metaculus-cup-fall-2026/",
        "test_questions": "https://www.metaculus.com/tournament/bot-testing-area/",
    }

    client = MetaculusClient()
    if run_mode == "tournament":
        seasonal_tournament_reports = asyncio.run(
            template_bot.forecast_on_tournament(
                client.CURRENT_AI_COMPETITION_ID, return_exceptions=True
            )
        )
        minibench_reports = asyncio.run(
            template_bot.forecast_on_tournament(
                client.CURRENT_MINIBENCH_ID, return_exceptions=True
            )
        )
        market_pulse_reports = asyncio.run(
            template_bot.forecast_on_tournament(
                33131, return_exceptions=True
            )
        )
        forecast_reports = seasonal_tournament_reports + minibench_reports + market_pulse_reports
    elif run_mode == "metaculus_cup":
        template_bot.skip_previously_forecasted_questions = False
        forecast_reports = asyncio.run(
            template_bot.forecast_on_tournament(
                client.CURRENT_METACULUS_CUP_ID, return_exceptions=True
            )
        )
    elif run_mode == "test_questions":
        template_bot.skip_previously_forecasted_questions = False
        forecast_reports = asyncio.run(
            template_bot.forecast_on_tournament(
                "bot-testing-area", return_exceptions=True
            )
        )

    template_bot.log_report_summary(forecast_reports)
    print_run_summary_banner(
        forecast_reports,
        will_publish=publish_to_metaculus,
        tournament_url=TOURNAMENT_URLS.get(run_mode),
    )
