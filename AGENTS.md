# Development and documentation guide



## Understand the work before designing it



- Identify the required behavior, explicit exclusions, and constraints before choosing an implementation.

- For a rewrite or major change, examine what works and what needs improvement. Preserve required behavior without assuming the existing structure should carry over.

- Treat examples as illustrations unless they are explicitly a complete list. Apply the underlying instruction to related cases within the requested scope.

- Before a substantial implementation, describe each component's responsibilities, what it owns, and how it interacts with other components. Use a system diagram to clarify those relationships.



## Keep the design simple and principled



- Use readable, idiomatic code and established practices for the language and tools.

- Give each component a clear responsibility. Organize source files around those responsibilities and keep tests separate from production code.

- Add an abstraction when it clarifies a responsibility or combines logic that must change together. Similar-looking code alone is not enough reason.

- Build for current requirements. Avoid layers that serve only hypothetical future needs.

- Keep exceptions with the component that owns the rule and make their purpose clear. Fix unclear ownership or inconsistent contracts instead of adding workarounds.

- Avoid unsafe shortcuts. Express contracts through the language's types, interfaces, and error handling.

- Group related statements and separate distinct steps with blank lines. Avoid long, uninterrupted blocks of code.



## Establish contracts at boundaries

x

- Validate inputs where they enter the system or cross a trust boundary. Keep checks for the same contract in one place.

- Define what successful validation guarantees. Let downstream code rely on those guarantees rather than repeating the checks.

- Validate again when data or conditions may have changed enough to invalidate an earlier guarantee.



## Make required resources available



- Ensure files and resources are available wherever the code builds or runs. Do not embed or load files that exist only in a developer's local environment.

- Check test fixtures into the repository or generate them during test setup.



## Document lasting knowledge



- Explain the current design, contracts, ownership, and constraints. Include rationale when it helps maintainers preserve or reconsider a design decision.

- Leave out private reasoning, conversation history, one-off bug corrections, and irrelevant alternatives.

- Give each idea one authoritative home. Link to it instead of repeating the explanation elsewhere.

- Put component contracts at their interfaces.

- Keep explanations of complex algorithms and terse or unintuitive logic beside the relevant code.

- Describe relationships between components in design documentation. Keep setup instructions in user documentation.

- Before adding a comment, try clearer names or structure. Comment only on reasons, constraints, or logic that still need explanation.



## Use simple, standard writing



- Use established formats, such as standard Markdown headings and lists. Avoid custom documentation syntax.

- Use the language's standard doc-comment format and sections supported by the project's documentation tools. Include parameters, return values, errors, and examples where useful.

- Write short, direct sentences with precise technical terms. Keep each paragraph or bullet focused on one point.

- Use specific language. Give readers enough detail to understand the point and act on it where needed.

- Use ordinary punctuation and characters. Avoid decorative typography, elaborate phrasing, and unnecessary vocabulary.
