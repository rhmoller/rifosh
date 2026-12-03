# Notebook

Findings and progress, written as the work happens. `LEARNINGS.md` holds what is settled about
the model and the machine; this folder holds how we got there, including what did not work.

| File | What |
|---|---|
| [progress.md](progress.md) | Status board: what works, where decode time goes against the budget, what is next. Kept current. |
| `YYYY-MM-DD-<topic>.md` | One entry per piece of work. Written once, then only corrected. |

## Writing an entry

- **Say what was measured and how**: the command, the preset, the date, the commit or branch.
  A number without its method cannot be checked or reproduced later.
- **Keep the dead ends.** A layout that was slower, and why, saves the next person from trying
  it again. Give the numbers.
- **Mark guesses as guesses.** Write "(guess)" or "(not measured)" next to anything inferred.
- **End with open questions and next steps.**
- When a finding is settled and matters beyond the work at hand, copy it into `LEARNINGS.md`
  and link the entry.

Update `progress.md` in the same commit as the work it describes.
