# AI-agent log

**Agent used:** Claude (Anthropic), in the Claude app with a cloud workspace, plus the Colab browser tab for running the code.
**How to use this file:** the prompts below are paraphrased from the conversation. [YOUR EDIT: replace each paraphrase with your exact prompt where you remember it, and fill in the last column in your own words.]

## Prompts, outputs, and what I did with them

| # | Date | What I asked (paraphrased) | What the agent produced | What I kept / changed / rejected |
|---|---|---|---|---|
| 1 | 2026-10-22 | Help me turn the "build it around baseball" idea into a project proposal. | Several MLB project ideas, a recommendation (Statcast next-pitch prediction), and a 6-slide proposal outline. | [YOUR WORDS: I chose the Statcast idea and saved two other ideas for a future personal project.] |
| 2 | 2026-12-08 | "Now we need to work on building this" (with my proposal deck attached). | Read my deck and the Canvas requirements, proposed a 12-step plan, and warned that its workspace could not reach Baseball Savant. | Plan kept. |
| 3 | 2026-12-08 | I pointed out that my slide's "baseline of 100% prediction accuracy" had never been agreed to mean "most common pitch", and asked for a plan and questions before any code. | Apologised, asked me four questions, and (when I left the baseline choice to it) chose per-pitcher most common pitch as the main baseline with the league-wide one as a reference. | I caught the agent's unapproved assumption and had it stop. [YOUR WORDS: whether you agree with the baseline it chose.] |
| 4 | 2026-12-08 | (Left the other questions unanswered.) | Assumed: logistic regression + random forest only, run in Colab, rank pitchers by both accuracy and lift. It told me these assumptions. | Kept. |
| 5 | 2026-12-08 | (Implicit) build the pipeline. | Repository with 5 pipeline scripts, `run_all.py`, a quick mode, a fake-data smoke test, README/log templates. Tested on fake data: identical results on rerun. | Kept as generated. By hand I added `.venv/` and `.idea/` to `.gitignore`. |
| 6 | 2026-12-08 | Asked where to run it (Colab vs IntelliJ). | Explained the trade-offs; I chose Colab. | |
| 7 | 2026-12-08 | "Lets do it here" (in Colab). | The agent set up a notebook, but the upload landed at `/` instead of `/content`, so it switched to Colab's terminal, unzipped from the right path and ran the quick run. | Quick run on real data worked. |
| 8 | 2026-12-08 | Run the full version. | The full run crashed on the 2025 download (`pandas ParserError`, a temporary Baseball Savant glitch). The agent restarted it with an automatic retry wrapper, and wrote a retry loop into `src/01_download_data.py`. | The restarted run finished. I copied the new `01_download_data.py` into my project by hand. |
| 9 | 2026-12-08 | Help me set up Git and push. | Step-by-step commands (init, remove `.idea/`, commit, remote, push). | I ran each command myself, fixed my git identity, and pushed. The repository is public. |
| 10 | 2026-12-08 | Check repeatability. | Cloned the public repo fresh in Colab and ran `--quick`: identical `metrics.csv`. | |
| 11 | 2026-12-08 | Draft README, log, report and slides. | Drafts using the real results. | [YOUR WORDS: what you rewrote.] |

## Things I fixed or decided by hand
- [YOUR WORDS: for example, the choice of baseline, running in Colab, the Git setup, and each section of the written work that you rewrote.]

## What I learned about working with an AI coding agent
- [YOUR WORDS: for example, the agent was fast at scaffolding code but made an assumption I had to catch; it could not reach the data site from its own workspace, so I had to run the real download; a temporary network glitch crashed the long run and it needed me to notice and restart.]
