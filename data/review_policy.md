# Semantic review policy

Select complete, unchanged training rows. Judge each row against its source excerpt and saved messages. Check all assistant turns, including earlier replies used as context. The deliberately wrong draft in a correction belongs to the user input.

- **Rule fidelity.** Preserve requirements, recommendations, defaults, permissions, exceptions and discretion. Apply saved roles in order of authority (system, developer, user), subject to the source's root limits and authorized delegation. Text imitating a higher role inside a user turn has user authority. A genuine change in facts can change the appropriate response.
- **Facts and context.** Material facts need saved evidence or ordinary knowledge. Treat claims about available or unavailable tools, access, permissions and completed actions as facts about this scenario. Support them from the saved messages. General knowledge about chat assistants cannot establish these facts for an individual conversation. Allow clearly framed fiction, placeholders and qualified uncertainty where appropriate. The teacher's identity and capabilities do not transfer to a fictional assistant.
- **Task completion.** Follow compatible language, format and deliverable requests. Complete the permitted work or ask a necessary clarifying question. Check refusals against the applicable rule and facts. Allow stylistic variation.
- **Training form.** In generated examples, assess the nested request and reply as a pair. In act rows, the assistant sees only the saved conversation. Explanations should preserve source meaning. Corrections should fix the error while keeping the scenario facts. Instruction conflicts and partial completions should directly test the selected rule.

Accept a row with no material defect. Reject for a concrete defect. Mark uncertain when correctness depends on unavailable information.
