# Final Reflection – PUSL 3205 Large Language Models and Generative AI

## Overview

Across these six projects I moved from classical machine learning to training a Transformer, fine-tuning an LLM, and building retrieval and agent systems. Each project showed me a different layer of how language models work, and together they changed how I think about building with AI.

## What I Learned

**Representation matters.** In Lab 01, switching from Bag-of-Words to TF-IDF with bigrams raised accuracy from about 80% to 83.5% with the same models. This taught me that how text is represented can matter as much as which model is used.

**Models fail in ways that reveal how they work.** Training a character-level Transformer on TinyStories (validation loss 0.9736, perplexity 2.65) showed me that a model with under a million parameters can learn punctuation, common words and basic story structure. It still produces spelling slips and artifacts like `â€`. The ablations also surprised me: more layers helped steadily, but splitting the same width across 8 heads instead of 4 made results slightly worse. More complexity does not automatically mean better performance.

**Fine-tuning needs a way to measure it.** For PixelBot, I designed seen, unseen and out-of-scope questions and ran a baseline before training. That made me think about evaluation before training, not after. The QLoRA setup (4-bit quantization with LoRA adapters) also showed me that fine-tuning is possible on a free T4 GPU.

**LLMs should not do everything.** In TillThen, I kept all arithmetic in ordinary code and used the LLM only to parse entries and write explanations. In the Student Agent, a simple rule-based router handled calendar requests because a 3B model often picked the wrong tool. In both cases, a reliable design came from deciding what the model should not do.

**Verification is hard.** In the corrective RAG project, adding a retrieval checker, retries and an evidence verifier was meant to reduce unsupported answers. The same 3B model was acting as both generator and judge, which limits how far its judgements can be trusted. Retries could also drift to loosely related text, and the full pipeline was much slower than the baseline. I learned that adding checks improves reliability only if the checks are themselves reliable, and that every safeguard has a latency cost.

## Challenges

- **Limited hardware:** Everything had to run on a T4 GPU or a local machine with small models, which constrained model size and evaluation speed.
- **Environment issues:** Dependency conflicts, deprecation warnings, PowerShell execution policies and OAuth setup took real time to resolve.
- **Unfinished work:** The TinyStories notebook ends with a truncated cell, and the PixelBot notebook stops before `SFTTrainer` is created, so I have no post-fine-tuning results to compare against my baseline. That is the biggest gap in my work.

## What I Would Do Differently

- Finish and verify every notebook cell end to end before writing up results.
- Use a larger model as the judge in the RAG evaluation and hand-label a sample to check agreement.
- Test TillThen with 5–8 real students instead of relying on assumptions about their habits.
- Add hybrid keyword and vector search and reranking to the RAG pipeline, since tables and course codes were a weak spot.
- Keep secrets such as `credentials.json` and `token.json` out of version control from the start.

## Responsible Use

Several projects handle sensitive data: financial entries in TillThen, personal facts in the agent's memory database, and Google Calendar access. This reinforced that privacy, consent, local processing and secure credential handling are part of the design from the start. I also used AI tools to help build parts of these projects, and I declared that use where required, and I reviewed and edited the output rather than accepting it unchanged.

## Conclusion

The main lesson across the module is that useful AI systems come from careful design around the model: good data and features, honest evaluation, clear limits on what the model is trusted to do, and attention to privacy. I now see a model as one component in a larger system, and I want to apply that to future projects.