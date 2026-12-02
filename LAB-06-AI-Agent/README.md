Intelligent Student AI Agent

A local AI assistant for students that runs entirely on your own computer using Ollama and LangChain. It remembers things about you, answers questions from a university handbook, does maths, and reads and creates events in your Google Calendar.

What it can do
Short-term memory: keeps the last 20 messages of the current conversation.
Long-term memory: saves facts you tell it (your name, degree, interests, goals) in a local SQLite database and recalls them in later sessions.
Working memory: tracks the current request and the last tool used.
Calculator: handles any maths safely, without using eval.
University knowledge (RAG): reads a PDF handbook, stores it in a Chroma vector database, and answers questions about programmes, modules, credits and regulations, mentioning the source page.
Google Calendar: shows today's schedule and creates new events. Before any event is created, the agent asks you to type y to approve.
Router: calendar requests are detected with simple rules and sent straight to the right tool, because a small 3B model often picks the wrong tool when it has many to choose from.
Files in this project

ragagent.py is the main program. This is the file you run.

calendar_tools.py contains the Google Calendar tools. ragagent.py imports it, so it must be in the same folder.

credentials.json is your Google OAuth Desktop client file, downloaded from Google Cloud Console.

token.json is created automatically after your first Google login. It stores your saved login.

student_memory.db is the long-term memory database. It is created automatically if it does not exist.

chroma_db is a folder created automatically on first run. It holds the indexed handbook.

agent.py and multi.py are earlier versions of the project (calculator only, and a Windows desktop assistant with Notepad, file search and system info). They are not needed to run the final agent. mem.py is the earlier memory-only version.

Requirements

Windows 10 or 11 is recommended (agent.py and multi.py use the Windows Calculator and Notepad). ragagent.py itself works on any system.

Python 3.10 or newer.

Ollama installed from https://ollama.com and running in the background.

A Google account, and a Google Cloud project with the Google Calendar API enabled.

Setup

Step 1. Put all the project files in one folder.

Step 2. Pull the two Ollama models. Open a terminal and run these two commands:

ollama pull llama3.2:3b
ollama pull qwen3-embedding:0.6b

Step 3. Install the Python packages:

pip install langchain-ollama langchain-core langchain-chroma langchain-text-splitters pypdf google-api-python-client google-auth-oauthlib google-auth-httplib2 pyautogui pygetwindow psutil

pyautogui, pygetwindow and psutil are only needed for agent.py and multi.py. You can skip them if you only run ragagent.py.

Step 4. Set the path to your handbook PDF. Open ragagent.py and edit the PDF_PATH line near the top so it points to your own PDF file. If the path does not exist, the first knowledge search will fail with "PDF not found".

Step 5. Set up Google Calendar access (first time only):

Go to Google Cloud Console and open your project.
Enable the Google Calendar API.
Under the OAuth consent screen, add your own Google account as a test user.
Create an OAuth client ID of type Desktop app and download it.
Save the downloaded file as credentials.json in the project folder.

If you ever want to use a different Google account or fix a login problem, delete token.json and run the agent again.

How to run

Make sure Ollama is running, then open a terminal in the project folder and run:

python ragagent.py

On the very first run:

The agent indexes your PDF into the chroma_db folder the first time you ask a university question. You will see "[RAG] Indexing the handbook". This happens only once and can take a few minutes.
The first time you use a calendar command, a browser window opens asking you to log in to Google and allow access. After you approve, token.json is saved and you will not be asked again.

Type exit or quit to stop the agent.

Example things to try
My name is Alex.
I study Computer Science.
What is my name?
What is 25 * 4?
How many credits does the degree need? (answered from the handbook)
What is on my schedule today?
Create an event called Study session tomorrow at 3pm.

For calendar events, the agent shows the title, date and time, and waits. Type y to create the event or n to cancel.

Settings you can change

These are at the top of ragagent.py.

MODEL: the chat model (default llama3.2:3b).

EMBED_MODEL: the embedding model for the handbook (default qwen3-embedding:0.6b).

PDF_PATH: the handbook PDF to index.

MAX_MESSAGES: how many messages short-term memory keeps (default 20).

DEBUG: set to False to hide the memory extraction debug output.

The time zone is set to Asia/Colombo in calendar_tools.py (TZ_NAME) and in the system prompt of ragagent.py. Change both if you live elsewhere.

Troubleshooting

"Calendar tools NOT loaded" warning at startup: the message shows the reason. Usually a Google package is missing (re-run the pip install above) or calendar_tools.py is not in the same folder as ragagent.py.

"PDF not found": fix PDF_PATH in ragagent.py.

Connection errors to the model: Ollama is not running. Start it and check that both models appear when you run: ollama list

Handbook answers look wrong after you change the PDF: delete the chroma_db folder so the new PDF is indexed on the next run.

Google login fails or says access blocked: make sure your account is added as a test user on the OAuth consent screen, then delete token.json and try again.

The agent picks the wrong tool or gives odd answers: llama3.2:3b is a small model. A larger model (set in MODEL) is more reliable if your computer can run it.

Security notes

credentials.json contains your Google client secret and token.json contains a login token that gives access to your calendar. Never share these files, upload them, or commit them to GitHub. If you use Git, add both file names (and student_memory.db, which holds personal facts) to .gitignore. If these files have ever been shared or posted anywhere, go to Google Cloud Console, delete or reset the client secret, revoke the token at https://myaccount.google.com/permissions, delete token.json, and generate new credentials.

The calculator in ragagent.py uses a safe parser. The older open_calculator tool in agent.py and multi.py uses eval on a filtered string, so avoid exposing it to untrusted input.

Notes

All language-model processing happens locally through Ollama. Only the Google Calendar tools contact the internet.