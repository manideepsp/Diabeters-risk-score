import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from chatbot.static_variables import *
from chatbot.qdrant import *
from chatbot.llm import chat_with_llm
from chatbot.ml import predict_risk_score_from_responses
from config import Config
import json
from typing import Any, Dict
from textwrap import dedent
from chatbot.chat_session import ChatSession


def router_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Route execution based on whether we have user input and completion status.
    Sets 'route' in state to one of: 'ask', 'answer', 'complete'.
    """
    current_id = state.get("current_id", 0)
    total = len(all_questions)
    if current_id is None or current_id >= total:
        state["route"] = "complete"
        state["next_step"] = "complete"
        return state
    user_input = (state.get("user_input") or "").strip()
    if user_input:
        state["route"] = "answer"
    else:
        state["route"] = "ask"
    return state


def prepare_question_node(state: Dict[str, Any], session: ChatSession) -> Dict[str, Any]:
    """
    Compute and store next question in state['current_question'] and pause.
    """
    responses = dict(state.get("responses", {}))
    current_id = state.get("current_id", 0)

    if current_id is None or current_id >= len(all_questions):
        state["next_step"] = "complete"
        state["current_id"] = None
        return state

    question = all_questions[current_id]

    if question.get("type") == "dependent":
        depends_on_key = question.get("depends_on")
        if depends_on_key and depends_on_key not in responses:
            state["current_id"] = current_id + 1
            state["next_step"] = "ask_next"
            return state
        options = question.get("options_source", {}).get(responses.get(depends_on_key), [])
        display_question = f"{question['question']} Options: {', '.join(options)}"
    else:
        if question.get("options"):
            display_question = f"{question['question']} Options: {', '.join(question['options'])}"
        else:
            display_question = question["question"]

    session.add_bot(display_question)
    state["current_question"] = {
        "question": display_question,
        "question_key": question["key"],
        "question_type": question["type"],
        "options": question.get("options", []),
        "question_id": current_id,
    }
    state["next_step"] = "awaiting_user"
    return state


def process_answer_node(state: Dict[str, Any], session: ChatSession) -> Dict[str, Any]:
    """
    Process state['user_input'] for the current question and advance.
    """
    responses = dict(state.get("responses", {}))
    history = list(state.get("history", []))
    current_id = state.get("current_id", 0)
    user_input = (state.get("user_input") or "").strip()

    if current_id is None or current_id >= len(all_questions):
        state["next_step"] = "complete"
        return state

    question = all_questions[current_id]

    # Build display question for logging only
    if question.get("type") == "dependent":
        depends_on_key = question.get("depends_on")
        options = question.get("options_source", {}).get(responses.get(depends_on_key), [])
        display_question = f"{question['question']} Options: {', '.join(options)}"
    else:
        if question.get("options"):
            display_question = f"{question['question']} Options: {', '.join(question['options'])}"
        else:
            display_question = question["question"]

    session.add_bot(display_question)

    parsed_value = None
    if question.get("type") == "options":
        session.add_user(user_input)
        parsed_value = user_input
    else:
        prompt = dedent(f"""
        You are a strict data validation assistant for a diabetes risk questionnaire.
        Your job is to cleanly and deterministically extract the correct answer 
        based on the question type.

        Question: {display_question}
        Expected Type: {question['type']}
        Available Options: {question.get('options', [])}

        User's Response: {user_input}

        Parse and return the cleaned answer according to these exact rules:

        1. If type == "number":
           - Extract the numeric value only.
           - Return it as an integer only (no units, no text, no decimals).

        2. If type == "options":
           - Find the closest valid option from the provided list.
           - Match case-insensitively.
           - Return only that option string.

        3. If type == "multioptions":
           - Identify all valid options mentioned in the user response.
           - Return them as a JSON list of strings (even if only one match).

        4. If type == "text":
           - Return the user's text as-is, trimmed and cleaned of punctuation.

        5. If type == "end":
           - Return exactly the string "end".

        6. If type is unknown:
           - Return null.

        Output only valid JSON in this format:
        {"{"}"Answer": <parsed_value>{"}"}

        Examples:
        - For number → {"{"}"Answer": 45{"}"}
        - For options → {"{"}"Answer": "Yes"{"}"}
        - For multioptions → {"{"}"Answer": ["Option1", "Option2"]{"}"}
        - For text → {"{"}"Answer": "I sometimes skip breakfast"{"}"}
        """).strip()

        raw_response = chat_with_llm(prompt)
        try:
            parsed_json = json.loads(raw_response.strip())
            parsed_value = parsed_json.get("Answer", None)
        except Exception:
            parsed_value = None
        session.add_user(user_input)

    if parsed_value is not None:
        responses[question["key"]] = parsed_value
        history.append(("bot", question["question"]))
        history.append(("user", parsed_value))
        state["responses"] = responses
        state["history"] = history
        if current_id + 1 < len(all_questions):
            state["current_id"] = current_id + 1
            state["next_step"] = "ask_next"
            state["user_input"] = ""
        else:
            state["current_id"] = None
            state["next_step"] = "complete"
            state["user_input"] = ""
    else:
        state["next_step"] = "ask_next"
        # keep same current_id to re-ask
    return state

def process_user_answer(
    state: Dict[str, Any], 
    session: ChatSession, 
    user_input: str, 
    question: Dict[str, Any], 
    current_id: int,
    session_id: str,
    user_id: int | None = None
) -> Dict[str, Any]:
    """
    Process user answer for a question. This is used by the REST API.
    """
    responses = dict(state.get("responses", {}))
    history = list(state.get("history", []))
    
    # Handle dependent questions
    if question.get("type") == "dependent":
        depends_on_key = question.get("depends_on")
        if depends_on_key and depends_on_key not in responses:
            return {
                **state,
                "current_id": current_id + 1,
                "next_step": "ask_next"
            }
        options = question.get("options_source", {}).get(responses.get(depends_on_key), [])
        display_question = f"{question['question']} Options: {', '.join(options)}"
    else:
        if question.get("options"):
            display_question = f"{question['question']} Options: {', '.join(question['options'])}"
        else:
            display_question = question["question"]
    
    session.add_bot(display_question)
    
    # For option-type questions, save the selected option directly without LLM parsing
    parsed_value = None
    if question.get("type") == "options":
        session.add_user(user_input)
        parsed_value = user_input
    else:
        # --- LLM prompt to parse/validate ---
        prompt = dedent(f"""
        You are a strict data validation assistant for a diabetes risk questionnaire.
        Your job is to cleanly and deterministically extract the correct answer 
        based on the question type.

        Question: {display_question}
        Expected Type: {question['type']}
        Available Options: {question.get('options', [])}

        User's Response: {user_input}

        Parse and return the cleaned answer according to these exact rules:

        1. If type == "number":
           - Extract the numeric value only.
           - Return it as an integer only (no units, no text, no decimals).

        2. If type == "options":
           - Find the closest valid option from the provided list.
           - Match case-insensitively.
           - Return only that option string.

        3. If type == "multioptions":
           - Identify all valid options mentioned in the user response.
           - Return them as a JSON list of strings (even if only one match).

        4. If type == "text":
           - Return the user's text as-is, trimmed and cleaned of punctuation.

        5. If type == "end":
           - Return exactly the string "end".

        6. If type is unknown:
           - Return null.

        Output only valid JSON in this format:
        {{"Answer": <parsed_value>}}

        Examples:
        - For number → {{"Answer": 45}}
        - For options → {{"Answer": "Yes"}}
        - For multioptions → {{"Answer": ["Option1", "Option2"]}}
        - For text → {{"Answer": "I sometimes skip breakfast"}}
        """).strip()

        raw_response = chat_with_llm(prompt)
        try:
            parsed_json = json.loads(raw_response.strip())
            parsed_value = parsed_json.get("Answer", None)
        except Exception:
            parsed_value = None
        
        session.add_user(user_input)

    # If answer is valid, save and move to next
    if parsed_value is not None:
        responses[question["key"]] = parsed_value
        history.append(("bot", question["question"]))
        history.append(("user", parsed_value))
        if current_id + 1 < len(all_questions):
            next_step = "ask_next"
            next_id = current_id + 1
        else:
            # Persist final responses for this session
            try:
                save_responses_to_db(session_id, responses, user_id=user_id)
            except Exception as _:
                pass
            print("✅ All demographic questions completed and saved.")
            next_step = "complete"
            next_id = None
    else:
        print("⚠️ I didn't understand your answer, let's try again.")
        next_step = "ask_next"
        next_id = current_id  # repeat same question

    return {
        **state,
        "responses": responses,
        "history": history,
        "current_id": next_id,
        "next_step": next_step
    }

def ask_demographics_node(state: Dict[str, Any], session: ChatSession) -> Dict[str, Any]:
    """
    Ask demographic questions sequentially using LLM to parse/validate answers.
    """
    responses = dict(state.get("responses", {}))
    history = list(state.get("history", []))
    current_id = state.get("current_id", 0)

    # Exit condition
    if current_id >= len(all_questions):
        print("✅ All demographic questions completed.")
        return {
            "next_step": "complete",
            "current_id": None
        }

    # Current question
    question = all_questions[current_id]

    # Handle dependent questions
    if question.get("type") == "dependent":
        depends_on_key = question["depends_on"]
        if depends_on_key not in responses:
            print(f"⚠️ Skipping '{question['key']}' because '{depends_on_key}' is not answered yet.")
            return {
                "current_id": current_id + 1,
                "next_step": "ask_next"
            }
        options = question["options_source"].get(responses[depends_on_key], [])
        display_question = f"{question['question']} Options: {', '.join(options)}"
    else:
        if question.get("options"):
            display_question = f"{question['question']} Options: {', '.join(question['options'])}"
        else:
            display_question = question["question"]

    # Ask the user
    print(f"BOT: {display_question}")
    user_input = input("👤 You: ").strip()
    session.add_bot(display_question)
    
    # For option-type questions, save the selected option directly without LLM parsing
    parsed_value = None
    if question.get("type") == "options":
        session.add_user(user_input)
        parsed_value = user_input
    else:
        # --- LLM prompt to parse/validate ---
        prompt = dedent(f"""
        You are a strict data validation assistant for a diabetes risk questionnaire.
        Your job is to cleanly and deterministically extract the correct answer 
        based on the question type.

        Question: {display_question}
        Expected Type: {question['type']}
        Available Options: {question.get('options', [])}

        User's Response: {user_input}

        Parse and return the cleaned answer according to these exact rules:

        1. If type == "number":
           - Extract the numeric value only.
           - Return it as an integer only (no units, no text, no decimals).

        2. If type == "options":
           - Find the closest valid option from the provided list.
           - Match case-insensitively.
           - Return only that option string.

        3. If type == "multioptions":
           - Identify all valid options mentioned in the user response.
           - Return them as a JSON list of strings (even if only one match).

        4. If type == "text":
           - Return the user's text as-is, trimmed and cleaned of punctuation.

        5. If type == "end":
           - Return exactly the string "end".

        6. If type is unknown:
           - Return null.

        Output only valid JSON in this format:
        {{"Answer": <parsed_value>}}a

        Examples:
        - For number → {{"Answer": 45}}
        - For options → {{"Answer": "Yes"}}
        - For multioptions → {{"Answer": ["Option1", "Option2"]}}
        - For text → {{"Answer": "I sometimes skip breakfast"}}
        """).strip()

        raw_response = chat_with_llm(prompt)
        try:
            parsed_json = json.loads(raw_response.strip())
            parsed_value = parsed_json.get("Answer", None)
        except Exception:
            parsed_value = None
        
        session.add_user(user_input)

    # If answer is valid, save and move to next
    if parsed_value is not None:
        responses[question["key"]] = parsed_value
        history.append(("bot", question["question"]))
        history.append(("user", parsed_value))
        if current_id + 1 < len(all_questions):
            next_step = "ask_next"
            next_id = current_id + 1
        else:
            save_responses_to_db(responses)
            print(session.get_messages())
            print("✅ All demographic questions completed and saved.")
            save_features_to_db(responses)
            next_step = "complete"
            next_id = None
    else:
        print("⚠️ I didn't understand your answer, let's try again.")
        next_step = "ask_next"
        next_id = current_id  # repeat same question

    return {
        "responses": responses,
        "history": history,
        "current_id": next_id,
        "next_step": next_step
    }




# assuming this already exists and works fine
# from your existing setup:
# qdrant_client = QdrantClient(...)
# get_response_from_qdrant(...)

client = get_qdrant_client()

def build_risk_assessment_prompt(state, session: ChatSession):
    """
    Builds a comprehensive prompt for diabetes risk scoring using LLM,
    augmented with medical context retrieved from Qdrant.
    """

    responses = state.get("responses", {})
    qdrant_client = state.get("qdrant_client")
    history = state.get("history", [])
    collection_name = Config.QDRANT_COLLECTION

    # 1️⃣ Create a textual summary of user responses
    user_summary = []
    for key, val in responses.items():
        user_summary.append(f"{key.replace('_', ' ').capitalize()}: {val}")
    summary_text = "\n".join(user_summary)

    # 2️⃣ Generate a semantic query based on symptoms/risk
    query_text = (
        "Provide medical knowledge about diabetes risk factors, "
        "related symptoms, and assessment guidelines for a person with the following details:\n"
        + summary_text
    )

    # 3️⃣ Compute ML risk score and derive risk level
    try:
        ml_score = predict_risk_score_from_responses(responses) or 0
    except Exception:
        ml_score = 0
    # Derive risk level thresholds from ML score
    if ml_score < 34:
        ml_risk_level = "Low"
    elif ml_score < 67:
        ml_risk_level = "Medium"
    else:
        ml_risk_level = "High"

    # 4️⃣ Fetch contextual data from Qdrant
    try:
        qdrant_results = get_response_from_qdrant(
            qdrant_client,
            collection_name=collection_name,
            query_vector=get_embedding(query_text),  # your working embedding fn
        )
    except Exception as e:
        print(f"⚠️ Qdrant retrieval failed: {e}")
        qdrant_results = ""

    # 5️⃣ Build a high-quality prompt for LLM
    system_prompt = (
        "You are a certified endocrinologist with 20+ years of clinical experience. "
        "Your task is to assess the user's likelihood of having diabetes based on their answers. "
        "Be analytical and factual. Use the provided ML-assessed risk score/level, the user responses, and the medical knowledge provided below."
        "Always tak in first person perspective as if you're referring to the patient."
    )

    full_prompt = f"""
        {system_prompt}

        === PATIENT RESPONSES ===
        {summary_text}

        === PROVIDED ML RISK ASSESSMENT ===
        risk_score: {ml_score}
        risk_level: {ml_risk_level}

        === RELEVANT MEDICAL KNOWLEDGE (FROM QDRANT) ===
        {qdrant_results}

        === TASK ===
        1. Analyze the responses and knowledge carefully.
        2. DO NOT estimate a new score. USE the provided risk_score and risk_level above.
        3. Generate evidence-based recommendations (Intervention) and a concise justification (Justification) aligned with the provided risk level.

        Output instructions:
        - Return a concise JSON object
        - Do NOT include any explanations outside the JSON
        - Do NOT include ```JSON``` markdown tags
        - Ensure valid JSON format
        - Do NOT include \n or extra spaces
        - Output must be a valid JSON object
        - Follow this exact format using the PROVIDED values for risk_level and risk_score:{{"risk_level": "{ml_risk_level}","risk_score": {ml_score},"Intervention": <Provide intervention to treat the risk>,"Justification": <detailed reasoning here>}}
        """

    # 5️⃣ Send to LLM
    response = chat_with_llm(full_prompt)

    llm_output = response
    LLM_RISK_ASSESSMENT_RESULT_INTERVENTIONS = llm_output
    # ML_RISK_ASSESSMENT_RESULT = predict_risk_score(responses)
    print("🔹 LLM RISK ASSESSMENT RESULT with INTERVENTIONS:\n", LLM_RISK_ASSESSMENT_RESULT_INTERVENTIONS)
    print("-" * 50)
    print("🔹 ML RISK ASSESSMENT RESULT:\n", )
    session.add_bot(LLM_RISK_ASSESSMENT_RESULT_INTERVENTIONS)
    session.add_bot("ML Risk Assessment Result unavailable")

    # 6️⃣ Try parsing the JSON result safely
    import json
    try:
        # Try to clean the output in case it has markdown code blocks
        cleaned_output = llm_output.strip()
        if cleaned_output.startswith("```"):
            # Remove markdown code blocks
            cleaned_output = cleaned_output.split("```")[1]
            if cleaned_output.startswith("json"):
                cleaned_output = cleaned_output[4:]
            cleaned_output = cleaned_output.strip()
        
        result_json = json.loads(cleaned_output)
        risk = result_json.get("risk_level", ml_risk_level)
        score = result_json.get("risk_score", ml_score)
        justification = result_json.get("Justification", result_json.get("reasoning", ""))
        interventions = result_json.get("Intervention", "")
    except Exception as e:
        print(f"Error parsing JSON: {e}")
        risk, score, justification, interventions = ml_risk_level, ml_score, llm_output, llm_output

    # 7️⃣ Update state
    state["risk"] = risk
    state["score"] = score
    state["interventions"] = interventions
    state["justification"] = justification
    history.append(("bot", f"Risk Level: {risk}\nScore: {score}\nInterventions: {interventions}\nJustification: {justification}"))
    state["history"] = history

    return state


# def save_and_score_node(state):
#     responses = state.get("responses", {})
#     history = state.get("history", [])
#     save_to_db(responses)
#     risk, score = diabetes_risk_score(responses)
#     state["risk"] = risk
#     state["score"] = score
#     result_text = f"\nYour estimated diabetes risk: {risk} (Score: {score})"
#     print(result_text)
#     history.append(("bot", result_text))
#     state["history"] = history
#     return state

# def intervention_node(state):
#     risk = state.get("risk", "Low")
#     responses = state.get("responses", {})
#     history = state.get("history", [])
#     client = state['qdrant_client']
#     collection_name = "diabetes-interventions"
#     # Vector logic—replace with your own if needed
#     vector = np.ones(1024).tolist() if risk == "High" else np.zeros(1024).tolist()
#     results = get_response_from_qdrant(client, collection_name, vector)
#     print(results)
#     history.append(("bot", results))
#     state["interventions"] = results
#     state["history"] = history
#     return state