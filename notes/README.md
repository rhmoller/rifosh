# Notebook

Findings and progress, written as the work happens. [LEARNINGS.md](LEARNINGS.md) holds what is
settled about the models and the machine; the rest of this folder holds how we got there,
including what did not work.

| File | What |
|---|---|
| [LEARNINGS.md](LEARNINGS.md) | What is settled about the models and the machine. Changed as findings settle. |
| [progress.md](progress.md) | Status board: what works, where decode time goes against the budget, what is next. Kept current. |
| [backlog.md](backlog.md) | What is unfinished and what nobody tried, each with what is known and its entry. An item leaves when it is done or decided against. |
| `YYYY-MM-DD-<topic>.md` | One entry per piece of work. Written once, then only corrected. |

## Writing an entry

- **Say what was measured and how**: the command, the preset, the date, the commit or branch.
  A number without its method cannot be checked or reproduced later.
- **Keep the dead ends.** A layout that was slower, and why, saves the next person from trying
  it again. Give the numbers.
- **Mark guesses as guesses.** Write "(guess)" or "(not measured)" next to anything inferred.
- **End with open questions and next steps.** What stays open goes to `backlog.md` too.
- When a finding is settled and matters beyond the work at hand, copy it into `LEARNINGS.md`
  and link the entry.

Update `progress.md` in the same commit as the work it describes.
