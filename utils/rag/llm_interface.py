"""LLM Interface using Ollama for local model inference."""

import json
import logging
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import ollama
import pandas as pd

from utils.rag.prompt_manager import get_prompt
from utils.rag.rag_pipeline import format_passages, retrieve_passages

logger = logging.getLogger(__name__)

MAX_TEXT_PREVIEW_N_CHAR: int = 150


class WorkflowTracer:
    """Workflow tracer for LLM interactions with JSON storage and human-readable export."""

    def __init__(self, output_dir: Path = Path("outputs/llm_traces")):
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.logger = logging.getLogger(__name__)

    def save_interaction(
        self,
        patient_id: str,
        prompt_name: str,
        patient_data: Dict,
        prediction: Dict,
        retrieved_passages: List[Dict],
        llm_response: str,
    ) -> Path:
        """Save LLM interaction to JSON file."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Structured JSON format
        trace_data = {
            "timestamp": timestamp,
            "patient_id": patient_id,
            "prompt_name": prompt_name,
            "patient_features": {k: str(v) for k, v in patient_data.items()},
            "prediction": {
                "probability": float(prediction["probability"]),
                "prediction_class": prediction["prediction_class"],
            },
            "retrieved_passages": [
                {
                    "text": p["chunk"],
                    "source": p["metadata"]["source"],
                    "page": p["metadata"]["page"],
                    "similarity": float(p["similarity"]),
                }
                for p in retrieved_passages
            ],
            "llm_response": llm_response,
        }

        # Save JSON
        json_filename = f"patient_{patient_id}_{prompt_name}_{timestamp}.json"
        json_filepath = self.output_dir / json_filename
        with open(json_filepath, "w") as f:
            json.dump(trace_data, f, indent=2)

        self.logger.info(f"Saved workflow trace to {json_filepath}")
        return json_filepath

    def to_readable(self, trace_data: Dict) -> str:
        """Convert JSON trace to human-readable format."""
        lines = [
            f"WORKFLOW TRACE - {trace_data['timestamp']}",
            "",
            f"Patient ID: {trace_data['patient_id']}",
            f"Prompt: {trace_data['prompt_name']}",
            "",
            "PATIENT FEATURES:",
            *[f"  {k}: {v}" for k, v in trace_data["patient_features"].items()],
            "",
            "MODEL PREDICTION:",
            f"  Risk: {trace_data['prediction']['probability']:.1%}",
            f"  Class: {trace_data['prediction']['prediction_class']}",
            "",
            f"RETRIEVED PASSAGES (Top {len(trace_data['retrieved_passages'])}):",
        ]

        for i, passage in enumerate(trace_data["retrieved_passages"], 1):
            lines.extend(
                [
                    f"  [{i}] {passage['source']} (Page {passage['page']}, Similarity: {passage['similarity']:.3f})",
                    f"      {passage['text'][:MAX_TEXT_PREVIEW_N_CHAR]}.",
                ]
            )

        lines.extend(
            [
                "",
                "LLM RESPONSE:",
                trace_data["llm_response"],
            ]
        )

        return "\n".join(lines)

    def save_readable(self, json_filepath: Path) -> Path:
        """Load JSON trace and save as human-readable text."""
        with open(json_filepath, "r") as f:
            trace_data = json.load(f)

        txt_filepath = json_filepath.with_suffix(".txt")
        txt_filepath.write_text(self.to_readable(trace_data))

        self.logger.info(f"Saved readable trace to {txt_filepath}")
        return txt_filepath


class OllamaLLM:
    """Stateful LLM interface for Ollama models."""

    def __init__(self, model: str = "llama3.1:8b", auto_pull: bool = True):
        """Initialize Ollama LLM."""
        self.model = model

        # Check if model is available
        try:
            ollama.show(model)
            logger.info(f"Model {model} is available")
        except Exception:
            if auto_pull:
                logger.info(f"Model {model} not found. Pulling from Ollama.")
                try:
                    ollama.pull(model)
                    logger.info(f"Successfully pulled {model}")
                except Exception as e:
                    raise RuntimeError(
                        f"Failed to pull model {model}. "
                        f"Make sure Ollama is installed and running. Error: {e}"
                    )
            else:
                raise RuntimeError(f"Model {model} not found. Install it with: ollama pull {model}")

    def generate(
        self,
        prompt: str,
        temperature: float = 0.7,
        max_tokens: int = 1000,
        top_p: float = 0.9,
        system_prompt: Optional[str] = None,
    ) -> str:
        """Generate response from prompt."""
        try:
            messages = []

            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})

            messages.append({"role": "user", "content": prompt})

            response = ollama.chat(
                model=self.model,
                messages=messages,
                options={
                    "temperature": temperature,
                    "num_predict": max_tokens,
                    "top_p": top_p,
                },
            )

            return response["message"]["content"]

        except Exception as e:
            logger.error(f"Error generating response: {e}")
            raise


def format_patient_features(patient_data) -> str:
    """Format patient data for prompt."""
    exclude_cols = ["patient_id", "diabetes", "diabetes_outcome"]

    if isinstance(patient_data, pd.Series):
        items = patient_data.items()
    else:
        items = patient_data.items() if isinstance(patient_data, dict) else []

    features = [f"- {col}: {value}" for col, value in items if col not in exclude_cols]
    return "\n".join(features) if features else "No features available"


def parse_function_call(text: str) -> Optional[Dict]:
    """Extract predict_diabetes function call from LLM output."""
    # Pattern: predict_diabetes(...)
    match = re.search(r"predict_diabetes\s*\((.*?)\)", text, re.DOTALL | re.IGNORECASE)
    if match:
        return {"function": "predict_diabetes", "args": match.group(1).strip()}

    # Pattern: TOOL_CALL: or Function: prefix
    if re.search(r"(?:TOOL_CALL|Function):\s*predict_diabetes", text, re.IGNORECASE):
        return {"function": "predict_diabetes", "args": ""}

    return None


def extract_interpretation(text: str) -> str:
    """Extract interpretation part from LLM output."""
    markers = [
        r"INTERPRETATION:\s*",
        r"Clinical Interpretation:\s*",
        r"CLINICAL INTERPRETATION:\s*",
    ]

    for marker in markers:
        match = re.search(marker, text, re.IGNORECASE)
        if match:
            return text[match.end() :].strip()

    return text.strip()


def interpret_patient(
    patient_data: pd.Series,
    llm: OllamaLLM,
    embedder,  # EmbeddingModel from rag_pipeline
    index_data: Dict,
    prompts: Dict,
    model_pipeline,  # sklearn pipeline
    prompt_name: str = "clinical_interpretation",
    top_k: int = 2,
    tracer: Optional[WorkflowTracer] = None,
) -> Dict[str, Any]:
    """Interpret patient diabetes risk using RAG-enhanced LLM with medical guidelines."""

    logger.info(f"Interpreting patient with {prompt_name} prompt")

    # Step 1: Run diabetes prediction
    X = patient_data.drop(["patient_id", "diabetes"], errors="ignore").to_frame().T
    prediction_proba = model_pipeline.predict_proba(X)[0, 1]
    prediction = int(prediction_proba >= 0.5)
    prediction_class = "Diabetic" if prediction == 1 else "Non-diabetic"

    logger.info(f"Prediction: {prediction_class} ({prediction_proba:.1%})")

    # Step 2: Build query and retrieve guidelines
    patient_features_str = format_patient_features(patient_data)
    query = (
        f"Diabetes risk assessment for patient with {prediction_proba:.1%} risk: "
        f"{patient_features_str[:MAX_TEXT_PREVIEW_N_CHAR]}"
    )

    passages = retrieve_passages(query, index_data, embedder, top_k=top_k)
    logger.info(f"Retrieved {len(passages)} relevant passages")

    # Step 3: Format passages for prompt
    retrieved_text = format_passages(passages)

    # Step 4: Get prompt and format
    prompt = get_prompt(prompts, prompt_name)

    user_prompt = prompt.format(
        retrieved_passages=retrieved_text,
        patient_features=patient_features_str,
        prediction_proba=prediction_proba,
        prediction_class=prediction_class,
    )

    # Step 5: Generate interpretation
    logger.info("Generating interpretation.")
    interpretation = llm.generate(
        user_prompt,
        system_prompt=prompt.system,
        **prompt.parameters,
    )

    # Step 6: Save workflow trace if tracer provided
    if tracer:
        patient_id = str(patient_data.get("patient_id", "unknown"))
        tracer.save_interaction(
            patient_id=patient_id,
            prompt_name=prompt_name,
            patient_data=patient_data.to_dict(),
            prediction={
                "probability": prediction_proba,
                "prediction_class": prediction_class,
            },
            retrieved_passages=passages,
            llm_response=interpretation,
        )

    return {
        "prediction": prediction,
        "probability": prediction_proba,
        "prediction_class": prediction_class,
        "retrieved_passages": passages,
        "interpretation": interpretation,
        "prompt_used": prompt_name,
        "prompt_version": prompt.version,
    }


def interpret_patient_with_function_calling(
    patient_data: pd.Series,
    llm: OllamaLLM,
    embedder,  # EmbeddingModel
    index_data: Dict,
    prompts: Dict,
    model_pipeline,  # sklearn pipeline
    prompt_name: str = "function_calling",
    top_k: int = 2,
    tracer: Optional[WorkflowTracer] = None,
) -> Dict[str, Any]:
    """Interpret patient using function calling pattern where LLM invokes prediction tool."""
    logger.info("Interpreting patient with function calling")

    patient_features_str = format_patient_features(patient_data)

    # Initial prompt asking LLM to call function
    prompt = get_prompt(prompts, prompt_name)
    initial_prompt = prompt.format(patient_features=patient_features_str)

    logger.info("Step 1: Asking LLM to call prediction tool.")
    llm_response = llm.generate(
        initial_prompt,
        system_prompt=prompt.system,
        **prompt.parameters,
    )

    # Parse function call
    function_call = parse_function_call(llm_response)

    workflow_trace = {
        "initial_response": llm_response,
        "function_call_detected": function_call is not None,
    }

    if not function_call:
        logger.warning("No function call detected in LLM response")
        return {
            **workflow_trace,
            "error": "LLM did not call prediction function",
            "interpretation": llm_response,
        }

    logger.info(f"Step 2: Function call detected: {function_call['function']}")

    # Execute function (predict diabetes)
    X = patient_data.drop(["patient_id", "diabetes"], errors="ignore").to_frame().T
    prediction_proba = model_pipeline.predict_proba(X)[0, 1]
    prediction = int(prediction_proba >= 0.5)
    prediction_class = "Diabetic" if prediction == 1 else "Non-diabetic"

    logger.info(f"Step 3: Prediction result: {prediction_class} ({prediction_proba:.1%})")

    workflow_trace["prediction"] = prediction
    workflow_trace["probability"] = prediction_proba
    workflow_trace["prediction_class"] = prediction_class

    # Retrieve guidelines based on prediction
    query = (
        f"Diabetes diagnosis guidelines for {prediction_class} patient "
        f"with {prediction_proba:.1%} risk"
    )
    passages = retrieve_passages(query, index_data, embedder, top_k=top_k)

    retrieved_text = format_passages(passages)
    workflow_trace["retrieved_passages"] = passages

    # Give LLM the function result and guidelines
    follow_up_prompt = f"""Function call result: predict_diabetes() returned: {prediction_proba:.1%} diabetes risk ({prediction_class})

    Relevant medical guidelines:
    {retrieved_text}

    Now provide your clinical interpretation based on these results and the guidelines. Remember to cite sources [Source: name, page X]."""

    logger.info("Step 4: Generating final interpretation.")
    interpretation = llm.generate(
        follow_up_prompt,
        temperature=prompt.parameters.get("temperature", 0.7),
        max_tokens=prompt.parameters.get("max_tokens", 1000),
    )

    workflow_trace["interpretation"] = interpretation
    workflow_trace["prompt_used"] = prompt_name
    workflow_trace["prompt_version"] = prompt.version

    # Save workflow trace if tracer provided
    if tracer:
        patient_id = str(patient_data.get("patient_id", "unknown"))
        tracer.save_interaction(
            patient_id=patient_id,
            prompt_name=prompt_name,
            patient_data=patient_data.to_dict(),
            prediction={
                "probability": prediction_proba,
                "prediction_class": prediction_class,
            },
            retrieved_passages=passages,
            llm_response=interpretation,
        )

    return workflow_trace
