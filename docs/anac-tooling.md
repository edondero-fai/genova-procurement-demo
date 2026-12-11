# Extend the Appalti ANAC tools

Run aggregates in Python over the existing procurement loaders. Start with `anac_queries.py` and add a measure, dimension, or validated query operation only when a demo request needs it. Reuse the sidebar scope and resolve labels locally.

- Use distinct CIGs for lot counts and monetary measures. Use distinct nonempty numbers of gara for procedure counts. Join awardees through CIG and count distinct linked suppliers within each group. A lot can belong to several supplier groups. ANAC amounts belong to lots, so avoid allocating them to individual suppliers.
- Use `procedure_lot_structure` for cumulative single-lot and multi-lot comparisons. Classify each numbered procedure by distinct CIGs in the available exports before applying filters. Sum only the lots in scope and disclose any lots excluded from the comparison because they lack a procedure number. The matched comparison in Analisi ANAC uses an equal number of lots per group.
- Use `apply_overlay` for counts and euro amounts on the same chart. Both aggregates reuse the same grouping and filters. Keep their Y scales independent and identify each axis by its measure and mark.
- Keep missing award amounts distinct from zero and show coverage for measures that rely on reported values or awardee links. The ordinary 2023 archive lacks awardee details and award amounts. Publication dates define the supported time dimensions.
- Register each tool in `dashboard_agents/anac/tools.py` with a strict typed schema, a bounded local operation, and a short description. Use explicit query IDs and validated chart IDs. Keep staged changes local until the turn completes. The renderer receives the validated spec and reads the aggregate locally.
- Use `update_network_detail` for the plot attached to the selected network bubble. Overlay lot counts and lot values on the same publication quarters, with separate scales for lots and euros. For an awardee, sum the full values of distinct linked lots. Pass only the selection type and plot settings to Luna.
- Return only small status and shape metadata to Luna. Keep values, result labels, source rows, and distinct-value catalogs out of API input and tool output. Treat the user prompt and model arguments as untrusted. Keep tool execution limited to approved operations.
- Update the runtime visualization guide when a capability changes. Test the new aggregate on a small fixture and use mocked OpenAI responses to verify the tool contract, chart behavior, and outbound payload.

## Extend the Analisi ANAC insight tools

The separate insight workflow in `dashboard_agents/anac/insights.py` resolves prompt scope before querying lots, even when the prompt names a dimension already filtered by the page. Return bounded aggregates to the model and use the same local evidence to render charts and verify claims. Keep lot-level descriptions out of the outbound payload until the model requests a capped record inspection tied to a completed evidence query. See the [insight instructions](../dashboard_agents/anac/prompts/insight_analysis.md) for supported analyses and the [README](../README.md) for building the versioned SQLite artifact.

For follow-ups, send metadata for the current findings and use `read_displayed_plot` when the answer needs plotted values. The tool reads the same data as the renderer and pages through matching rows. Plot IDs apply to the current analysis.

Use `add_related_plot` to show an alternate view or a new evidence-backed comparison below a main plot. Each main plot shows its latest detail. A replacement gets a new plot ID, and other visible plots keep their IDs. Send the display position separately for references such as the second plot.

An attached chart selection supplies its plot ID and selected groups. The scope step can use the underlying lots for a drill-down or keep the page scope for a comparison. The app resolves selected combinations locally against the chart data.

The selection panel shows the matching lot records. Automatic commentary receives a breakdown of these records and structured fields for the three largest selected lots or the lots in selected pairs. Lot titles appear in the local detail panel. Sending titles to the model still requires a capped record inspection in chat.

The floating chat keeps the session transcript and sends the six most recent completed exchanges. Filter and plot changes are marked in the transcript. Each exchange identifies whether the display has changed since it occurred.
