"""
Part D: Google Calendar tools for the agent.
  - check_todays_schedule : list today's events
  - create_calendar_event : create an event (after the user approves)

Needs credentials.json (OAuth Desktop client) in the same folder as this file.
The first run opens a browser to log in and then saves token.json.
"""
import os
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from langchain_core.tools import tool

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CREDENTIALS_FILE = os.path.join(BASE_DIR, "credentials.json")
TOKEN_FILE = os.path.join(BASE_DIR, "token.json")
SCOPES = ["https://www.googleapis.com/auth/calendar"]
TZ_NAME = "Asia/Colombo"
TZ = ZoneInfo(TZ_NAME)


# ---------------------------------------------------------------
# Google authentication (OAuth)
# ---------------------------------------------------------------
def get_service():
    """Log in to Google once, then reuse the saved token."""
    creds = None
    if os.path.exists(TOKEN_FILE):
        creds = Credentials.from_authorized_user_file(TOKEN_FILE, SCOPES)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())  # silently renew an expired token
        else:
            flow = InstalledAppFlow.from_client_secrets_file(CREDENTIALS_FILE, SCOPES)
            creds = flow.run_local_server(port=0)  # opens the browser
        with open(TOKEN_FILE, "w") as f:
            f.write(creds.to_json())

    return build("calendar", "v3", credentials=creds)


# ---------------------------------------------------------------
# Tool 1: today's schedule
# ---------------------------------------------------------------
@tool
def check_todays_schedule() -> str:
    """List all events in the user's Google Calendar for today.
    Use this when the user asks about today's schedule, plans or free time."""
    try:
        now = datetime.now(TZ)
        start = now.replace(hour=0, minute=0, second=0, microsecond=0)
        end = start + timedelta(days=1)

        events = (
            get_service().events()
            .list(
                calendarId="primary",
                timeMin=start.isoformat(),
                timeMax=end.isoformat(),
                singleEvents=True,
                orderBy="startTime",
            )
            .execute()
            .get("items", [])
        )
    except Exception as e:
        return f"Could not read the calendar: {e}"

    if not events:
        return "No events scheduled for today."

    lines = []
    for e in events:
        s = e["start"].get("dateTime", e["start"].get("date"))
        if "T" in s:  # timed event -> show just the time
            s = datetime.fromisoformat(s).strftime("%I:%M %p")
        lines.append(f"- {s}: {e.get('summary', '(no title)')}")
    return "Today's events:\n" + "\n".join(lines)


# ---------------------------------------------------------------
# Tool 2: create an event (with human approval)
# ---------------------------------------------------------------
@tool
def create_calendar_event(summary: str, start_iso: str, end_iso: str = "") -> str:
    """Create an event in the user's Google Calendar.
    'summary' is the event title.
    'start_iso' is the start as ISO 8601, e.g. '2026-11-16T10:00:00'.
    'end_iso' is the end in the same format; leave empty for a 1-hour event."""
    try:
        start = datetime.fromisoformat(start_iso)
        start = start if start.tzinfo else start.replace(tzinfo=TZ)
        end = datetime.fromisoformat(end_iso) if end_iso else start + timedelta(hours=1)
        end = end if end.tzinfo else end.replace(tzinfo=TZ)
    except ValueError:
        return "Invalid date. Use ISO 8601, e.g. 2026-11-16T10:00:00."

    if end <= start:
        return "The end time must be after the start time."

    # Human-in-the-loop: nothing is created until the user types y
    answer = input(
        f"\n[APPROVAL NEEDED] Create '{summary}' on "
        f"{start:%Y-%m-%d} from {start:%I:%M %p} to {end:%I:%M %p}? (y/n): "
    )
    if answer.strip().lower() != "y":
        return "The user declined. The event was NOT created."

    try:
        body = {
            "summary": summary,
            "start": {"dateTime": start.isoformat(), "timeZone": TZ_NAME},
            "end": {"dateTime": end.isoformat(), "timeZone": TZ_NAME},
        }
        event = get_service().events().insert(calendarId="primary", body=body).execute()
        return f"Event '{summary}' created. Link: {event.get('htmlLink')}"
    except Exception as e:
        return f"Could not create the event: {e}"