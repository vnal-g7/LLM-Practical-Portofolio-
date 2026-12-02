# Lab 02: AI in Everyday Challenges — TillThen (Group 8)

**Module:** PUSL 3205 – Large Language Models and Generative AI  
**Challenge:** Group 8 – The Budget-Challenged Student  
**Product Concept:** **TillThen** (*Know what you can spend today*)

---

## Objective

Apply Large Language Models (LLMs) as a product-development partner to solve an everyday student challenge—helping budget-challenged students understand, control, and manage small daily expenses[cite: 4, 7].

---

## Repository Structure (`Lab-02-LLM-Everyday-Life/`)

* `README.md` – Product concept, features, LLM role, development process, and presentation overview[cite: 2, 4, 7]
* `prototype.html` – Interactive browser demo of Quick Log and Can I Afford It?[cite: 7, 8]
* `group-activity/group-members.md` – Group 8 members and responsibilities[cite: 2, 4]
* `group-activity/activity-outcomes.md` – Key outcomes and product deliverables[cite: 2, 4]
* `group-activity/discussion-summary.md` – Summary of group ideation, review, and presentation notes[cite: 2, 4]
* `screenshots/` – Mock-up (`mockup.png`) and demo/presentation screenshots[cite: 2, 7]

---

## 1. Problem

Students make many small daily payments across food, transportation, coffee, printing, subscriptions, shopping, and social activities[cite: 4, 7]. Individual purchases seem minor, but they accumulate quickly[cite: 4, 7]. Monthly summaries arrive too late to change habits, and filling out manual expense forms feels tedious[cite: 7].

## 2. Target User

University students (roughly ages 18–25) managing a monthly allowance or part-time income on a smartphone who want quick answers without maintaining spreadsheets[cite: 7].

* **Example persona:** A student receiving a monthly allowance who runs low during the final week due to frequent small outlays[cite: 7].

## 3. Product Concept

**TillThen** is a mobile budgeting assistant focused on a single actionable question: *"How much can I safely spend today and still last until my next allowance?"*[cite: 7]

`Safe to spend today = (balance - upcoming bills - savings goal) / days until next allowance`[cite: 7]

* **Example:** `(18,400 - 2,400 - 3,000) / 13 = Rs. 1,000` per day[cite: 7].
* The daily allowance is computed at the start of each day, and that day's logged spending is deducted from it[cite: 7].

## 4. Key Features

| Feature | What It Does | Why It Helps |
| :--- | :--- | :--- |
| Safe-to-Spend | Displays one daily spending figure | Simpler to act on than multi-chart dashboards |
| Quick Log | Parses natural entries like `"kottu 650"` into item, amount, and category | Keeps logging fast |
| Small-Leak Detector | Groups recurring small purchases | Highlights hidden drains on budget |
| Can I Afford It? | Simulates the impact of a planned purchase before buying | Encourages proactive control rather than post-hoc tracking |
| Subscription Radar | Alerts users ahead of recurring renewals | Prevents unexpected deductions |
| Social Split | Tracks shared expenses and balances in group outings | Simplifies splitting costs with peers |
| Weekly Recap | Gives a concise summary and one practical adjustment | Reinforces habits without guilt |

## 5. How an LLM Works Inside TillThen

* Parses free-text expense entries into structured fields (item, amount, category)[cite: 7].
* Generates brief plain-language explanations and one actionable suggestion[cite: 7].
* **Deterministic math boundary:** Arithmetic and budget calculations stay in standard code rather than the LLM so figures remain exact and consistent[cite: 7].
* Users can override categories, and only task-relevant inputs are passed to the model[cite: 7].

## 6. Prototype & Visuals

* `prototype.html`: Standalone interactive prototype demonstrating **Quick Log** and **Can I Afford It?** using sample figures (`Rs. 13,000` over `13` days) and keyword rules in place of live LLM/banking integrations[cite: 7, 8].
* `screenshots/`: Place `mockup.png` and any prototype/presentation screenshots here (e.g., `![TillThen mock-up](screenshots/mockup.png)`)[cite: 2, 7].

## 7. Development Process & LLM Usage

1. **Define:** Framed the challenge around understanding, controlling, and managing daily spending[cite: 4, 7].
2. **Ideate:** Centered the product around a daily safe-to-spend number[cite: 7].
3. **Prioritise:** Selected high-utility, low-friction features[cite: 7].
4. **Prototype:** Created the concept write-up, mock-up plan, and interactive `prototype.html` demo[cite: 7, 8].
5. **Review:** Documented limitations, data privacy considerations, and next steps[cite: 7].

An LLM was used as a product-development partner from the Group 8 brief to help draft the concept, naming, features, documentation, and prototype code, followed by manual review and refinement[cite: 4, 7].

## 8. Limitations and Next Steps

* Conduct user interviews and usability testing (e.g., 5–8 students) to validate workflows[cite: 7].
* Add gentle reminders or receipt/SMS support for missed logs[cite: 7].
* Adapt the formula for irregular or variable income[cite: 7].
* Implement explicit user consent, encryption, and data deletion controls for financial data[cite: 7].
'@ | Set-Content -Path "Lab-02-LLM-Everyday-Life\README.md" -Encoding UTF8

@'
# Group 8 — Group Members

**Challenge:** Group 8 – The Budget-Challenged Student[cite: 4]

| Name | Student ID | Role / Contribution |
| :--- | :--- | :--- |
| *Add member name* | *Add ID* | *Concept / Prototyping / Documentation / Presentation* |
| *Add member name* | *Add ID* | *Concept / Prototyping / Documentation / Presentation* |
'@ | Set-Content -Path "Lab-02-LLM-Everyday-Life\group-activity\group-members.md" -Encoding UTF8

@'
# Group 8 — Activity Outcomes

**Product:** **TillThen** (*Know what you can spend today*)[cite: 7]

## Deliverables Produced

* **Product Concept & Positioning:** Defined a daily safe-to-spend budget formula and student persona for managing small daily expenses[cite: 4, 7].
* **Feature Set:** Specified seven core features (*Safe-to-Spend*, *Quick Log*, *Small-Leak Detector*, *Can I Afford It?*, *Subscription Radar*, *Social Split*, and *Weekly Recap*)[cite: 7].
* **Interactive Demo (`prototype.html`):** Built a working HTML/JS prototype for logging expenses (`item amount`) and checking affordability before spending[cite: 7, 8].
* **Visual & Presentation Materials:** Prepared mock-up/screenshot assets under `screenshots/` and a 2–3 minute pitch covering the problem, product, development process, and LLM usage[cite: 2, 4, 7].
'@ | Set-Content -Path "Lab-02-LLM-Everyday-Life\group-activity\activity-outcomes.md" -Encoding UTF8

@'
# Group 8 — Discussion Summary

## Key Points Discussed

* **Core Pain Point:** Students struggle less with big-ticket items and more with frequent small expenses (food, transport, coffee, printing, subscriptions, shopping, outings) that erode allowances unnoticed[cite: 4, 7].
* **Design Choice:** Showing a single *safe-to-spend today* figure is more actionable than complex charts or end-of-month totals[cite: 7].
* **LLM vs. Code Split:** Using LLMs for text parsing and plain-language summaries while keeping financial math in deterministic code avoids calculation errors[cite: 7].
* **Review & Next Steps:** Highlighted the need for student user testing, handling irregular income, and protecting sensitive financial data[cite: 7].
'@ | Set-Content -Path "Lab-02-LLM-Everyday-Life\group-activity\discussion-summary.md" -Encoding UTF8

@'
<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>TillThen prototype</title>
<style>
body{font-family:system-ui,sans-serif;background:#eef2f1;color:#17302b;margin:0;padding:16px}
main{max-width:380px;margin:auto}section{background:#fff;border-radius:16px;padding:16px;margin-bottom:12px}
#safe{font-size:40px;font-weight:700;color:#0f766e;margin:0}
input{width:100%;box-sizing:border-box;padding:10px;margin-bottom:8px;font-size:16px}
button{background:#0f766e;color:#fff;border:0;border-radius:20px;padding:10px 18px;font-size:15px}
</style></head><body><main>
<h1>TillThen</h1>
<section>Left to spend today<p id="safe"></p><small>Sample data: Rs. 13,000 free for 13 days</small></section>
<section><h3>Quick log</h3><input id="log" placeholder="e.g. kottu 650"><button id="add">Add</button><ul id="list"></ul></section>
<section><h3>Can I afford it?</h3><input id="price" type="number" min="1" placeholder="Price in Rs."><button id="ask">Check</button><p id="answer"></p></section>
<small>Demo only. Nothing is saved, and simple rules stand in for the LLM.</small>
</main>
<script>
const FREE=13000, DAYS=13, DAILY=FREE/DAYS;
let spent=0;
const $=id=>document.getElementById(id);
const rs=n=>(n<0?"-":"")+"Rs. "+Math.abs(Math.floor(n)).toLocaleString("en-US");
const category=s=>/coffee|tea|kottu|rice|lunch|snack/i.test(s)?"Food":/bus|train|tuk|taxi/i.test(s)?"Transport":/print|copy/i.test(s)?"Printing":"Other";
function show(){$("safe").textContent=rs(DAILY-spent);}
$("add").onclick=()=>{
  const m=$("log").value.trim().match(/^(.+?)\s+(\d+(\.\d+)?)$/);
  if(!m){alert("Type an item and an amount, e.g. bus 100");return;}
  spent+=Number(m[2]);
  const li=document.createElement("li");
  li.textContent=m[1]+" · "+category(m[1])+" · "+rs(Number(m[2]));
  $("list").appendChild(li);$("log").value="";$("answer").textContent="";show();
};
$("ask").onclick=()=>{
  const p=Number($("price").value);
  if(!(p>0)){$("answer").textContent="Enter a price first.";return;}
  const left=FREE-spent-p;
  $("answer").textContent=left<0?"Not within this budget. You would be short by "+rs(-left)+".":
    "Your daily limit for the other "+(DAYS-1)+" days would be "+rs(left/(DAYS-1))+".";
};
show();
</script></body></html>
'@ | Set-Content -Path "Lab-02-LLM-Everyday-Life\prototype.html" -Encoding UTF8
```[cite: 2, 4, 7, 8]

*Verification:* `Get-ChildItem "Lab-02-LLM-Everyday-Life" -Recurse` shows `README.md`, `prototype.html`, `group-activity\`, and `screenshots\`.

2. **Copy any screenshots/mock-up images you have into `Lab-02-LLM-Everyday-Life\screenshots\`:**

```powershell
Copy-Item -Path "C:\path\to\your\lab2\screenshots\*" -Destination "Lab-02-LLM-Everyday-Life\screenshots\"
```[cite: 2]

*Verification:* `Get-ChildItem "Lab-02-LLM-Everyday-Life\screenshots"` lists your image files.

3. **Fill in your group member details in `Lab-02-LLM-Everyday-Life\group-activity\group-members.md`, then stage, commit, and push:**

```powershell
git add Lab-02-LLM-Everyday-Life/
git commit -m "Add Lab 02 Group 8 (TillThen) files and documentation"
git push
```[cite: 2, 4, 7]

*Verification:* `git status` shows no uncommitted changes in `Lab-02-LLM-Everyday-Life/`, and the folder appears on GitHub.