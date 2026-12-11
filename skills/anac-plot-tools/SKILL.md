---
name: anac-plot-tools
description: Design and extend the Appalti ANAC dashboard's LLM query and chart tools. Use when adding a chart, comparison, or drill-down that Luna can request, or when deciding how a user question should map to data and a plot.
---

# Write Appalti ANAC plot tools

Start with [the ANAC tool guide](../../docs/anac-tooling.md). Inspect the existing query, chart renderer, and dashboard view before adding a tool. Reuse an existing calculation or renderer when it answers the same question at the same grain.

## Translate intent into data and a plot

Identify the measure, comparison, grouping, and time scope first. These decisions define what the chart needs to show. Use the resulting data shape and cardinality to decide which chart can show it clearly.

| What the user wants to see | Query result | Plot |
|---|---|---|
| Which centres had the highest lot value in 2025 | Lot value by centre within 2025 | Ranked horizontal bars |
| How lot value evolved by quarter | Lot value at each publication quarter | Chronological line of levels |
| How much lot value rose or fell from 2024 to 2025 | Both annual levels and their signed difference | Bars for the two levels with the signed difference shown explicitly, or a table for exact values |
| Which centres grew most from 2024 to 2025 | One signed difference per centre, computed from the same two periods | Diverging bars around zero |
| How quarter-over-quarter growth evolved | A signed change at each quarter relative to the preceding quarter | Zero-centred bars, or a line when the shape of the change series matters |
| Where procurement activity concentrates across centres and quarters | One measure per centre and quarter | Heatmap, with a local click-through to the matching lots when needed |

A time field alone does not determine the plot. A request to compare two years can call for paired bars, while a request for the trajectory across many quarters calls for a line. Honor a requested chart type if it can represent the intended comparison faithfully. Use a table for exact values or dense results, and a metric for a single total.

For explicit change, define the baseline and comparison periods and whether the measure is an absolute difference or a relative percentage. Compute changes locally after aggregating each period at the same grain. Subtract baseline from comparison for absolute change. For relative change, divide that difference by the baseline and format the ratio as a percentage. Preserve missing comparisons and undefined percentages at a zero baseline. Use comparable time windows or label partial periods. For period-over-period changes, pair adjacent calendar periods and preserve gaps.

## Choose among three kinds of tools

- **Query tools** prepare the data for the comparison. Extend `query_anac` for operations that compose with existing measures, grouping, or filters. Give specialized analyses a typed local query when they have their own matching or eligibility rules.
- **Chart tools** add or update a visualization. Use `apply_chart` for standard plots, with a validated query reference, chart kind chosen by Luna, and optional chart ID. Keep axes, labels, and other display details in the renderer.
- **Interaction tools** control what the dashboard does with an existing view. Use `update_network` for the cost-centre layer and node focus. A highlight preserves the graph and emphasizes connected nodes and edges. A filter rebuilds the network from the matching lots. Use `update_network_detail` for the selected bubble’s quarterly plot, including overlays of lot count and lot value with axes for each unit. Keep user-driven interactions, such as clicking a heatmap cell to open its lots, in the renderer. Add a model-callable action when a prompt needs to trigger or configure the interaction.

## Validate the result

- Describe the chart choices supported by the deployed schemas in [Luna's instructions](../../dashboard_agents/anac/prompts/dashboard_assistant.md). If an explicit comparison needs a calculation the query layer cannot perform, surface that limitation and offer a view of the underlying levels.
- Validate the intended query grain, scope, units, and shape in code. Keep computed values and detail rows local. Return only query status and shape to Luna. Verify the change with prompts that differ only in intent, such as “mostra il valore per trimestre” and “mostra la variazione rispetto al trimestre precedente.”
