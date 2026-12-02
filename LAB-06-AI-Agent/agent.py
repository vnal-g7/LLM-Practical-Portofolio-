import time
import subprocess
import pyautogui
import pygetwindow as gw
from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage

# ---------------------------------------------------------------
# Step 4: Initialize the LLM
# ---------------------------------------------------------------
llm = ChatOllama(model="llama3.2:3b", temperature=0)


# ---------------------------------------------------------------
# Step 5: Create the calculator tool
# ---------------------------------------------------------------
@tool
def open_calculator(expression: str) -> str:
    """Open the Windows Calculator and calculate a maths expression such as '7*4'.
    Use this tool for ANY calculation."""
    # Only allow digits and maths symbols (eval is dangerous otherwise)
    allowed = set("0123456789+-*/(). ")
    if not set(expression) <= allowed:
        return "Invalid expression."
    result = eval(expression)

    # Open Calculator (works with the modern Windows 10/11 app)
    subprocess.Popen("start calc", shell=True)
    time.sleep(3)  # wait for the app to appear

    # Find the Calculator window and bring it to the front
    windows = gw.getWindowsWithTitle("Calculator")
    if not windows:
        return "Calculator window not found."
    try:
        windows[0].activate()
    except Exception:
        pass
    time.sleep(1)

    # Clear Calculator, type the expression, press Enter
    pyautogui.press("esc")
    pyautogui.write(expression, interval=0.15)
    pyautogui.press("enter")

    return f"Typed {expression} into Calculator. The result is {result}."


# ---------------------------------------------------------------
# Step 6: Register the tool with the LLM
# ---------------------------------------------------------------
tools = [open_calculator]
tool_map = {t.name: t for t in tools}
llm_with_tools = llm.bind_tools(tools)


# ---------------------------------------------------------------
# Step 7: The agent execution loop
# ---------------------------------------------------------------
SYSTEM_PROMPT = """You are a helpful assistant.
For ANY calculation you MUST call the open_calculator tool.
Never calculate the answer yourself.
After the tool returns, tell the user the result."""


def run_agent(user_input):
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=user_input),
    ]

    while True:
        response = llm_with_tools.invoke(messages)
        messages.append(response)

        # No tool requested -> this is the final answer
        if not response.tool_calls:
            return response.content

        # Run every tool the model asked for
        for call in response.tool_calls:
            print(f"\n[TOOL SELECTED] {call['name']}")
            print(f"[TOOL ARGUMENTS] {call['args']}")

            result = tool_map[call["name"]].invoke(call["args"])
            print(f"[TOOL RESULT] {result}")

            messages.append(ToolMessage(content=result, tool_call_id=call["id"]))


# ---------------------------------------------------------------
# Step 8: Run and test
# ---------------------------------------------------------------
if __name__ == "__main__":
    while True:
        user_input = input("\nYou: ")
        if user_input.lower() in ["exit", "quit"]:
            break
        print("\nAgent:", run_agent(user_input))