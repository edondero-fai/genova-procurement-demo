# Extend the Appalti ANAC tools

Run aggregates in Python over the existing procurement loaders. Start with `anac_queries.py` and add a measure, dimension, or validated query operation only when a demo request needs it. Reuse the sidebar scope and resolve labels locally.

- Use distinct CIGs for lot counts and monetary measures. Use distinct nonempty numbers of gara for procedure counts. Join awardees through CIG and count distinct linked suppliers within each group. A lot can belong to several supplier groups. ANAC amounts belong to lots, so avoid allocating them to individual suppliers.
- Keep missing award amounts distinct from zero and show coverage for measures that rely on reported values or awardee links. The ordinary 2023 archive lacks awardee details and award amounts. Publication dates define the supported time dimensions.
- Register each tool in `dashboard_agents/anac/tools.py` with a strict typed schema, a bounded local operation, and a short description. Use explicit query IDs and validated chart IDs. Keep staged changes local until the turn completes. The renderer receives the validated spec and reads the aggregate locally.
- Use `update_network_detail` for the plot attached to the selected network bubble. Overlay lot counts and lot values on the same publication quarters, with separate scales for lots and euros. For an awardee, sum the full values of distinct linked lots. Pass only the selection type and plot settings to Luna.
- Return only small status and shape metadata to Luna. Keep values, result labels, source rows, and distinct-value catalogs out of API input and tool output. Treat the user prompt and model arguments as untrusted. Keep tool execution limited to approved operations.
- Update the runtime visualization guide when a capability changes. Test the new aggregate on a small fixture and use mocked OpenAI responses to verify the tool contract, chart behavior, and outbound payload.
