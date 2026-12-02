import os
import time
import platform
import subprocess
from datetime import datetime

import psutil
import pyautogui
import pygetwindow as gw
from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage

# ---------------------------------------------------------------
# Initialize the LLM
# ---------------------------------------------------------------
llm = ChatOllama(model="llama3.2:3b", temperature=0)


# ---------------------------------------------------------------
# Helper: bring a window to the front so pyautogui types into it
# ---------------------------------------------------------------
def focus_window(title):
    windows = gw.getWindowsWithTitle(title)
    if not windows:
        return False
    try:
        windows[0].activate()
    except Exception:
        pass
    time.sleep(1)
    return True


# ---------------------------------------------------------------
# Tool 1: Calculator (from the earlier step)
# ---------------------------------------------------------------
@tool
def open_calculator(expression: str) -> str:
    """Open the Windows Calculator and calculate a maths expression such as '7*4'.
    Use this tool for ANY calculation."""
    expression = expression.replace("×", "*").replace("x", "*").replace("÷", "/")
    allowed = set("0123456789+-*/(). ")
    if not set(expression) <= allowed:
        return "Invalid expression."
    result = eval(expression)

    subprocess.Popen("start calc", shell=True)
    time.sleep(3)
    if not focus_window("Calculator"):
        return "Calculator window not found."

    pyautogui.press("esc")
    pyautogui.write(expression, interval=0.15)
    pyautogui.press("enter")
    return f"Typed {expression} into Calculator. The result is {result}."


# ---------------------------------------------------------------
# Tool 2: Date and time
# ---------------------------------------------------------------
@tool
def get_date_time() -> str:
    """Get the current date and time. Use this when the user asks for the
    date, the day or the time."""
    return datetime.now().strftime("%A, %d %B %Y, %I:%M %p")


# ---------------------------------------------------------------
# Tool 3: Notepad
# ---------------------------------------------------------------
@tool
def open_notepad(text: str) -> str:
    """Open Windows Notepad and write the given text into it.
    'text' is only the words to write, for example 'Hello Students'."""
    subprocess.Popen("start notepad", shell=True)
    time.sleep(3)
    if not focus_window("Notepad"):
        return "Notepad window not found."

    pyautogui.write(text, interval=0.05)
    return f"Opened Notepad and wrote: {text}"


# ---------------------------------------------------------------
# Tool 4: File search
# ---------------------------------------------------------------
@tool
def search_files(directory: str, query: str) -> str:
    """Search for files inside a directory and its sub-folders.
    'directory' is a folder path such as 'D:\\MSC AI'.
    'query' is a file extension such as '.pdf' or part of a file name."""
    if not os.path.isdir(directory):
        return f"Directory not found: {directory}"

    query = query.lower().lstrip("*")
    matches = []
    for root, _, files in os.walk(directory):
        for name in files:
            lower = name.lower()
            if query.startswith("."):
                if lower.endswith(query):
                    matches.append(os.path.join(root, name))
            elif query in lower:
                matches.append(os.path.join(root, name))

    if not matches:
        return f"No files matching '{query}' found in {directory}."
    return f"Found {len(matches)} file(s):\n" + "\n".join(matches[:50])


# ---------------------------------------------------------------
# Tool 5: File creation
# ---------------------------------------------------------------
@tool
def create_text_file(path: str, content: str) -> str:
    """Create a text file. 'path' is the full path including the file name,
    for example 'D:\\MSC AI\\test.txt'. 'content' is the text to write inside."""
    try:
        folder = os.path.dirname(path)
        if folder:
            os.makedirs(folder, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        return f"Created file {path} with content: {content}"
    except Exception as e:
        return f"Could not create file: {e}"


# ---------------------------------------------------------------
# Tool 6: System information
# ---------------------------------------------------------------
@tool
def get_system_info() -> str:
    """Get the operating system, processor and memory (RAM) of this computer.
    Use this when the user asks for computer specifications."""
    mem = psutil.virtual_memory()
    return (
        f"Operating system: {platform.system()} {platform.release()}\n"
        f"Processor: {platform.processor()}\n"
        f"CPU cores: {psutil.cpu_count(logical=False)} physical, "
        f"{psutil.cpu_count()} logical\n"
        f"Memory: {mem.total / 1024**3:.1f} GB total, "
        f"{mem.available / 1024**3:.1f} GB available"
    )


# ---------------------------------------------------------------
# Register all tools with the LLM
# ---------------------------------------------------------------
tools = [
    open_calculator,
    get_date_time,
    open_notepad,
    search_files,
    create_text_file,
    get_system_info,
]
tool_map = {t.name: t for t in tools}
llm_with_tools = llm.bind_tools(tools)


# ---------------------------------------------------------------
# System prompt: tells the model WHEN to use each tool
# ---------------------------------------------------------------
SYSTEM_PROMPT = """You are a helpful desktop assistant on Windows.
Rules:
- For ANY calculation you MUST call open_calculator. Never calculate yourself.
- For date or time questions call get_date_time.
- To write text in Notepad call open_notepad.
- To find files call search_files.
- To create a file call create_text_file.
- For computer specifications call get_system_info.
After a tool returns, briefly tell the user the result."""


# ---------------------------------------------------------------
# Agent execution loop
# ---------------------------------------------------------------
def run_agent(user_input):
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=user_input),
    ]

    for _ in range(5):  # safety limit so it can never loop forever
        response = llm_with_tools.invoke(messages)
        messages.append(response)

        if not response.tool_calls:
            return response.content

        for call in response.tool_calls:
            print(f"\n[TOOL SELECTED] {call['name']}")
            print(f"[TOOL ARGUMENTS] {call['args']}")

            try:
                result = tool_map[call["name"]].invoke(call["args"])
            except Exception as e:
                result = f"Tool error: {e}"
            print(f"[TOOL RESULT] {result}")

            messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))

    return "Sorry, I could not finish that request."


# ---------------------------------------------------------------
# Run and test
# ---------------------------------------------------------------
if __name__ == "__main__":
    while True:
        user_input = input("\nYou: ")
        if user_input.lower() in ["exit", "quit"]:
            break
        print("\nAgent:", run_agent(user_input))