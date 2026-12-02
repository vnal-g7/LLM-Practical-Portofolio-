import re
import ast
import json
import sqlite3
import operator
from datetime import datetime

from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage

# ---------------------------------------------------------------
# Settings
# ---------------------------------------------------------------
MODEL = "llama3.2:3b"
DB_FILE = "student_memory.db"
MAX_MESSAGES = 20   # short-term memory window
DEBUG = True        # prints what the extractor produced; set False when done

llm = ChatOllama(model=MODEL, temperature=0)
# Separate model object that is forced to answer in valid JSON (for extraction)
llm_json = ChatOllama(model=MODEL, temperature=0, format="json")


# ===============================================================
# LONG-TERM MEMORY (SQLite)
# ===============================================================
def init_db():
    """Create the memories table if it does not exist yet."""
    with sqlite3.connect(DB_FILE) as db:
        db.execute(
            """CREATE TABLE IF NOT EXISTS memories (
                   id INTEGER PRIMARY KEY AUTOINCREMENT,
                   content TEXT UNIQUE,
                   created TEXT
               )"""
        )


def save_memory(fact):
    """Save one fact. Returns False if it was already stored."""
    with sqlite3.connect(DB_FILE) as db:
        try:
            db.execute(
                "INSERT INTO memories (content, created) VALUES (?, ?)",
                (fact.strip(), datetime.now().isoformat(timespec="seconds")),
            )
            return True
        except sqlite3.IntegrityError:
            return False


# Common words ignored when searching memory
STOP_WORDS = {
    "what", "whats", "is", "my", "the", "a", "an", "do", "you", "i", "me", "am",
    "are", "of", "to", "in", "and", "about", "know", "tell", "who", "hi", "im",
    "it", "for", "on", "remember", "does", "your", "have", "was",
}


def search_memories(query):
    """Find stored facts that share a keyword with the query."""
    words = [w for w in re.findall(r"\w+", query.lower())
             if w not in STOP_WORDS and len(w) > 2]
    if not words:
        return []
    condition = " OR ".join(["lower(content) LIKE ?"] * len(words))
    with sqlite3.connect(DB_FILE) as db:
        rows = db.execute(
            f"SELECT content FROM memories WHERE {condition}",
            [f"%{w}%" for w in words],
        ).fetchall()
    return [r[0] for r in rows]


# ---------------------------------------------------------------
# Fact extraction: rules first (reliable), LLM second (flexible)
# ---------------------------------------------------------------
QUESTION_WORDS = {
    "what", "whats", "what's", "who", "how", "when", "where", "why", "which",
    "can", "could", "do", "does", "did", "is", "are", "tell", "show",
}


def is_question(text):
    words = text.strip().lower().split()
    return text.strip().endswith("?") or (bool(words) and words[0] in QUESTION_WORDS)


def extract_with_rules(text):
    """Regular expressions for the most common facts. Fast and predictable."""
    facts = []

    m = re.search(r"(?i)\b(?:my name is|call me|i am called)\s+([a-z][\w'-]*)", text)
    if m:
        facts.append(f"User's name is {m.group(1).capitalize()}")

    m = re.search(r"(?i)\bi (?:study|am studying|'m studying)\s+(.+?)(?:[.,!?]|$| at | and i )", text)
    if m:
        facts.append(f"User studies {m.group(1).strip()}")

    m = re.search(r"(?i)\bi (?:like|love|enjoy)\s+(.+?)(?:[.,!?]|$| and i )", text)
    if m:
        facts.append(f"User likes {m.group(1).strip()}")

    return facts


def extract_with_llm(text):
    """Fallback: ask the LLM (in JSON mode) for other lasting facts about the user."""
    prompt = (
        "You extract lasting personal facts about the USER from their message "
        "(name, degree, interests, goals, preferences).\n"
        'Reply with JSON like {"facts": ["User\'s name is Alex"]}.\n'
        'If the message has no lasting personal fact, reply {"facts": []}.\n\n'
        'Example: "I want to become a data scientist" -> '
        '{"facts": ["User wants to become a data scientist"]}\n'
        'Example: "what time is it" -> {"facts": []}\n\n'
        f'Message: "{text}"'
    )
    try:
        raw = llm_json.invoke(prompt).content
        if DEBUG:
            print(f"[DEBUG] LLM extraction output: {raw}")
        data = json.loads(raw)
        facts = data.get("facts", []) if isinstance(data, dict) else []
    except Exception:
        return []
    return [f for f in facts if isinstance(f, str) and f.strip()][:3]


def extract_memories(text):
    if is_question(text):
        return []
    facts = extract_with_rules(text)
    if not facts:
        facts = extract_with_llm(text)
    return facts


# ===============================================================
# TOOLS
# ===============================================================
# Safe maths evaluator (no eval)
OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
    ast.USub: operator.neg, ast.UAdd: operator.pos,
}


def safe_eval(expression):
    expression = (expression.replace("×", "*").replace("x", "*")
                  .replace("÷", "/").replace("^", "**"))

    def ev(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            return OPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in OPS:
            return OPS[type(node.op)](ev(node.operand))
        raise ValueError("Unsupported expression")

    return ev(ast.parse(expression.strip(), mode="eval").body)


@tool
def calculator(expression: str) -> str:
    """Calculate a maths expression such as '25*4'.
    Use this tool for ANY calculation."""
    try:
        return f"The result of {expression} is {safe_eval(expression)}"
    except Exception as e:
        return f"Invalid expression: {e}"


@tool
def search_student_memory(query: str) -> str:
    """Search stored information about the user, such as their name, degree,
    interests or goals. Use this ONLY when the user ASKS a question about
    themselves or about something they told you earlier."""
    found = search_memories(query)
    if not found:
        return "No matching memories found."
    return "\n".join(found)


tools = [calculator, search_student_memory]
tool_map = {t.name: t for t in tools}
llm_with_tools = llm.bind_tools(tools)


# ===============================================================
# SYSTEM PROMPT (includes WORKING MEMORY)
# ===============================================================
def build_system_prompt(working_memory):
    return f"""You are an intelligent student assistant.
Today is {datetime.now():%A, %d %B %Y}.

Rules:
1. If the user TELLS you something about themselves (e.g. "my name is Alex"),
   just reply warmly and acknowledge it. Do NOT call any tool.
2. If the user ASKS about themselves or something they told you before
   (e.g. "what is my name?"), call search_student_memory.
3. For ANY maths, call calculator. Never calculate yourself.
4. For greetings and normal chat, answer directly without tools.
5. Only say you remember something if a tool result or this conversation shows it.
   If the tool finds nothing, say you don't know yet. Never invent facts.

Working memory (current task): {json.dumps(working_memory)}"""


# ===============================================================
# AGENT TURN
# ===============================================================
def run_turn(history, working_memory, user_text):
    # 1) LONG-TERM: detect and save new facts
    facts = extract_memories(user_text)
    if facts:
        print("\n[NEW MEMORIES DETECTED]")
        for fact in facts:
            if save_memory(fact):
                print(f"[SAVED] {fact}")
            else:
                print(f"[ALREADY KNOWN] {fact}")
    else:
        print("\n[MEMORY] No new information to save.")

    # 2) SHORT-TERM: add the message and trim old ones
    history.append(HumanMessage(content=user_text))
    if len(history) > MAX_MESSAGES:
        del history[: len(history) - MAX_MESSAGES]

    # 3) WORKING MEMORY: reset for the current request
    working_memory.clear()
    working_memory["current_request"] = user_text

    messages = [SystemMessage(content=build_system_prompt(working_memory))] + history

    # 4) AGENT LOOP
    for _ in range(5):
        response = llm_with_tools.invoke(messages)
        messages.append(response)
        history.append(response)

        if not response.tool_calls:
            print("\n[SHORT-TERM MEMORY] Conversation updated.")
            return response.content

        for call in response.tool_calls:
            print(f"\n[TOOL SELECTED] {call['name']}")
            print(f"[TOOL ARGUMENTS] {call['args']}")
            try:
                result = tool_map[call["name"]].invoke(call["args"])
            except Exception as e:
                result = f"Tool error: {e}"
            print(f"[TOOL RESULT] {result}")

            working_memory["last_tool"] = call["name"]
            tool_msg = ToolMessage(content=str(result), tool_call_id=call["id"])
            messages.append(tool_msg)
            history.append(tool_msg)

    return "Sorry, I could not complete that request."


# ===============================================================
# MAIN
# ===============================================================
if __name__ == "__main__":
    init_db()
    history = []         # short-term memory
    working_memory = {}  # working memory

    print("=" * 36)
    print(" INTELLIGENT STUDENT AI AGENT")
    print(" SHORT-TERM MEMORY")
    print(" LONG-TERM SQLITE MEMORY")
    print(" WORKING MEMORY")
    print("=" * 36)

    while True:
        user_text = input("\nYou: ").strip()
        if user_text.lower() in ["exit", "quit"]:
            break
        if user_text:
            print("\nAgent:", run_turn(history, working_memory, user_text))