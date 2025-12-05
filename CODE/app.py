"""
Flask REST API for Diabetes Chatbot
"""
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import sys
import os
import uuid
from typing import Dict, Any

# Add chatbot directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'chatbot'))

# Get the directory of this file
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, 'static')

from chatbot.graph_builder import get_graph
from chatbot.graph_state import DiabetesChatbotState
from chatbot.qdrant import get_qdrant_client, check_if_collection_exist
from chatbot.graph_nodes import build_risk_assessment_prompt
from chatbot.chat_session import ChatSession
from chatbot.static_variables import all_questions
from db.db_helpers import init_db, save_assessment_to_db, save_features_to_db
from db.models import User
from werkzeug.security import generate_password_hash, check_password_hash
from db.db import SessionLocal
from config import Config
from chatbot.ml import train_model, predict_risk_score_from_responses

app = Flask(__name__, static_folder=STATIC_DIR, static_url_path='')
CORS(app)  # Enable CORS for all routes

# In-memory session storage
sessions: Dict[str, Dict[str, Any]] = {}

# Initialize Qdrant client
qdrant_client = get_qdrant_client()
check_if_collection_exist(qdrant_client, Config.QDRANT_COLLECTION)

# Initialize database
try:
    init_db()
except Exception as _:
    pass


def create_session() -> str:
    """Create a new chat session"""
    session_id = str(uuid.uuid4())
    graph, session = get_graph()
    
    initial_state: DiabetesChatbotState = {
        "responses": {},
        "history": [],
        "qdrant_client": qdrant_client,
        "risk": "",
        "score": 0,
        "interventions": "",
        "current_id": 0,
        "next_step": "ask_next"
    }
    
    # Drive graph once to produce the first question (router -> prepare_question -> END)
    state_after = graph.invoke(initial_state)

    sessions[session_id] = {
        "graph": graph,
        "session": session,
        "state": state_after,
        "current_question": state_after.get("current_question")
    }

    return session_id


def get_next_question(state: Dict[str, Any], max_iterations: int = 100) -> Dict[str, Any]:
    """Get the next question to ask based on current state"""
    current_id = state.get("current_id", 0)
    iterations = 0
    
    while iterations < max_iterations:
        iterations += 1
        
        if current_id is None or current_id >= len(all_questions):
            return {
                "question": None,
                "type": "complete",
                "message": "All questions completed. Processing risk assessment..."
            }
        
        question = all_questions[current_id]
        responses = state.get("responses", {})
        
        # Handle conditional questions (e.g., gender == "Female")
        if question.get("condition"):
            condition = question.get("condition", {})
            should_skip = False
            for key, value in condition.items():
                if responses.get(key) != value:
                    should_skip = True
                    break
            if should_skip:
                current_id += 1
                continue
        
        # Handle dependent questions
        if question.get("type") == "dependent":
            depends_on_key = question.get("depends_on")
            if depends_on_key and depends_on_key not in responses:
                # Skip this question and move to next
                current_id += 1
                continue
            options = question.get("options_source", {}).get(responses.get(depends_on_key), [])
            display_question = f"{question['question']} Options: {', '.join(options)}"
        else:
            if question.get("options"):
                display_question = f"{question['question']} Options: {', '.join(question['options'])}"
            else:
                display_question = question["question"]
        
        return {
            "question": display_question,
            "question_key": question["key"],
            "question_type": question["type"],
            "options": question.get("options", []),
            "question_id": current_id
        }
    
    # If we've iterated too many times, return complete
    return {
        "question": None,
        "type": "complete",
        "message": "All questions completed. Processing risk assessment..."
    }


@app.route('/api', methods=['GET'])
def api_info():
    """API information endpoint"""
    return jsonify({
        "message": "Diabetes Chatbot REST API",
        "version": "1.0.0",
        "endpoints": {
            "health": "/api/health",
            "signup": "POST /api/auth/signup",
            "login": "POST /api/auth/login",
            "create_session": "POST /api/sessions",
            "send_message": "POST /api/sessions/<session_id>/message",
            "get_question": "GET /api/sessions/<session_id>/question",
            "get_history": "GET /api/sessions/<session_id>/history",
            "get_assessment": "GET /api/sessions/<session_id>/assessment"
        },
        "documentation": "See README.md for API documentation"
    }), 200


@app.route('/api/debug/users', methods=['GET'])
def debug_list_users():
    try:
        with SessionLocal() as db:
            rows = (
                db.query(User.id, User.username, User.created_at)
                .order_by(User.id.desc())
                .limit(50)
                .all()
            )
            users = [
                {"id": r.id, "username": r.username, "created_at": r.created_at.isoformat() if r.created_at else None}
                for r in rows
            ]
            return jsonify({"count": len(users), "users": users}), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/api/auth/signup', methods=['POST'])
def signup():
    data = request.get_json() or {}
    required = ["username", "password"]
    for k in required:
        if not data.get(k):
            return jsonify({"error": f"{k} is required"}), 400
    username = data["username"].strip().lower()
    password_hash = generate_password_hash(data["password"].strip())
    try:
        with SessionLocal() as db:
            existing = db.query(User).filter(User.username == username).first()
            if existing:
                return jsonify({"error": "Username already exists"}), 409
            user = User(
                username=username,
                password_hash=password_hash,
                name=data.get("name"),
                dob=data.get("dob"),
                gender=data.get("gender"),
                place=data.get("place"),
                industry=data.get("industry"),
            )
            db.add(user)
            db.commit()
            db.refresh(user)
            return jsonify({"message": "Signup successful", "user_id": user.id}), 201
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/api/auth/login', methods=['POST'])
def login():
    data = request.get_json() or {}
    username = (data.get("username") or "").strip().lower()
    password = (data.get("password") or "").strip()
    if not username or not password:
        return jsonify({"error": "username and password are required"}), 400
    try:
        with SessionLocal() as db:
            user = db.query(User).filter(User.username == username).first()
            if not user or not check_password_hash(user.password_hash, password):
                return jsonify({"error": "Invalid credentials"}), 401
            return jsonify({"message": "Login successful", "user_id": user.id}), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({"status": "healthy", "message": "Diabetes Chatbot API is running"})


@app.route('/api/sessions', methods=['POST'])
def create_chat_session():
    """Create a new chat session"""
    try:
        session_id = create_session()
        payload = request.get_json(silent=True) or {}
        user_id = payload.get("user_id") if isinstance(payload, dict) else None
        session_data = sessions[session_id]
        if user_id is not None:
            session_data["user_id"] = user_id
        
        # First question is prepared by the graph during session creation
        first_question = session_data["state"].get("current_question") or {
            "question": None,
            "type": "complete",
            "message": "All questions completed. Processing risk assessment..."
        }
        
        return jsonify({
            "session_id": session_id,
            "message": "Session created successfully",
            "current_question": first_question
        }), 201
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/api/sessions/<session_id>/message', methods=['POST'])
def send_message(session_id: str):
    """Send a message to the chatbot"""
    if session_id not in sessions:
        return jsonify({"error": "Session not found"}), 404
    
    data = request.get_json()
    if not data or "message" not in data:
        return jsonify({"error": "Message is required"}), 400
    
    user_message = data["message"].strip()
    if not user_message:
        return jsonify({"error": "Message cannot be empty"}), 400
    
    try:
        session_data = sessions[session_id]
        state = session_data["state"]
        graph = session_data["graph"]
        session = session_data["session"]
        
        # Drive the graph by setting user_input and invoking
        state["user_input"] = user_message
        updated_state = graph.invoke(state)
        sessions[session_id]["state"] = updated_state

        # If risk assessment is completed, persist and return
        if updated_state.get("next_step") == "complete" and updated_state.get("current_id") is None:
            try:
                uid = sessions.get(session_id, {}).get("user_id")
                ml_score = predict_risk_score_from_responses(updated_state.get("responses", {}))
                aid = save_assessment_to_db(
                    session_id=session_id,
                    risk_level=updated_state.get("risk", "Unknown"),
                    risk_score=int(updated_state.get("score", 0) or 0),
                    ml_risk_score=ml_score,
                    interventions=str(updated_state.get("interventions", "")),
                    justification=str(updated_state.get("justification", "")),
                    user_id=uid,
                )
                try:
                    save_features_to_db(updated_state.get("responses", {}), assessment_id=aid, user_id=uid)
                    if Config.TRAIN_MODEL_ENABLED:
                        train_model()
                except Exception:
                    pass
            except Exception as _:
                pass

            return jsonify({
                "message": "Risk assessment completed",
                "risk_level": updated_state.get("risk", "Unknown"),
                "risk_score": updated_state.get("score", 0),
                "interventions": updated_state.get("interventions", ""),
                "justification": updated_state.get("justification", ""),
                "history": session.get_messages(),
                "completed": True
            }), 200

        # Otherwise, return the next question prepared by the graph
        next_question = updated_state.get("current_question")
        return jsonify({
            "message": "Answer processed successfully",
            "next_question": next_question,
            "history": session.get_messages(),
            "completed": False
        }), 200
        
    except Exception as e:
        import traceback
        return jsonify({
            "error": str(e),
            "traceback": traceback.format_exc()
        }), 500


@app.route('/api/sessions/<session_id>/question', methods=['GET'])
def get_current_question(session_id: str):
    """Get the current question for a session"""
    if session_id not in sessions:
        return jsonify({"error": "Session not found"}), 404
    
    try:
        session_data = sessions[session_id]
        state = session_data["state"]
        question = state.get("current_question") or {
            "question": None,
            "type": "complete",
            "message": "All questions completed. Processing risk assessment..."
        }
        
        return jsonify({
            "current_question": question,
            "progress": {
                "current_id": state.get("current_id", 0),
                "total_questions": len(all_questions),
                "completed": state.get("current_id") is None or state.get("current_id") >= len(all_questions)
            }
        }), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/api/sessions/<session_id>/history', methods=['GET'])
def get_chat_history(session_id: str):
    """Get chat history for a session"""
    if session_id not in sessions:
        return jsonify({"error": "Session not found"}), 404
    
    try:
        session_data = sessions[session_id]
        session = session_data["session"]
        state = session_data["state"]
        
        return jsonify({
            "history": session.get_messages(),
            "responses": state.get("responses", {}),
            "risk_level": state.get("risk", ""),
            "risk_score": state.get("score", 0),
            "interventions": state.get("interventions", "")
        }), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/api/sessions/<session_id>/state', methods=['GET'])
def get_session_state(session_id: str):
    """Get the current state of a session"""
    if session_id not in sessions:
        return jsonify({"error": "Session not found"}), 404
    
    try:
        session_data = sessions[session_id]
        state = session_data["state"]
        
        # Remove qdrant_client from response (not JSON serializable)
        response_state = {k: v for k, v in state.items() if k != "qdrant_client"}
        
        return jsonify({
            "state": response_state,
            "current_question": get_next_question(state)
        }), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/api/sessions/<session_id>/assessment', methods=['GET'])
def get_risk_assessment(session_id: str):
    """Get risk assessment results for a session"""
    if session_id not in sessions:
        return jsonify({"error": "Session not found"}), 404
    
    try:
        session_data = sessions[session_id]
        state = session_data["state"]
        
        risk_level = state.get("risk", "")
        risk_score = state.get("score", 0)
        interventions = state.get("interventions", "")
        justification = state.get("justification", "")
        
        if not risk_level:
            return jsonify({
                "message": "Risk assessment not yet completed. Please complete all questions first.",
                "completed": False
            }), 200
        
        return jsonify({
            "risk_level": risk_level,
            "risk_score": risk_score,
            "interventions": interventions,
            "justification": justification,
            "completed": True
        }), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/api/sessions/<session_id>', methods=['DELETE'])
def delete_session(session_id: str):
    """Delete a chat session"""
    if session_id not in sessions:
        return jsonify({"error": "Session not found"}), 404
    
    try:
        del sessions[session_id]
        return jsonify({"message": "Session deleted successfully"}), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/api/sessions', methods=['GET'])
def list_sessions():
    """List all active sessions"""
    return jsonify({
        "sessions": list(sessions.keys()),
        "count": len(sessions)
    }), 200


# Static file serving routes (must be last to not interfere with API routes)
@app.route('/', methods=['GET'])
def index():
    """Serve the frontend HTML"""
    return send_from_directory(STATIC_DIR, 'index.html')


@app.route('/<path:path>')
def serve_static(path):
    """Serve static files"""
    # Don't serve API routes
    if path.startswith('api/'):
        return jsonify({"error": "Not found"}), 404
    return send_from_directory(STATIC_DIR, path)


if __name__ == '__main__':
    app.run(debug=False, host='0.0.0.0', port=5000, use_reloader=False)

