const namespace = "http://www.w3.org/2000/svg";
const radians = Math.PI / 180;
const viewKey = Symbol.for("genova.anac.networkView");
const initialCategoryCount = 4;

export default function ({ parentElement, data, setStateValue }) {
    const graph = parentElement.querySelector("svg");
    const legend = parentElement.querySelector(".network-legend");
    const viewControls = parentElement.querySelector(".network-view-controls");
    const rotation = viewControls.querySelector("input");
    const degrees = viewControls.querySelector("output");
    const reset = viewControls.querySelector("button");
    const details = parentElement.querySelector(".network-selection");
    const scrubber = parentElement.querySelector(".network-quarter");
    const periodLabel = parentElement.querySelector(".network-period");
    const play = parentElement.querySelector(".network-play");
    const coverageLabel = parentElement.querySelector(".network-coverage");
    const trend = parentElement.querySelector(".network-trend");
    const trendPlot = trend.querySelector("svg");
    const trendLabel = trend.querySelector("figcaption");
    const purchaseDetails = parentElement.querySelector(".network-purchase-details");
    const shell = parentElement.querySelector(".network-shell");
    const stage = parentElement.querySelector(".network-stage");
    const ranking = parentElement.querySelector(".network-ranking");
    const rankingList = ranking.querySelector("ol");
    const rankingToggle = ranking.querySelector(".network-ranking-toggle");
    if (data.landing) {
        shell.classList.add("network-landing");
        shell.insertBefore(scrubber.closest(".network-timeline"), stage);
        shell.insertBefore(viewControls, details);
        shell.querySelector(".network-key").hidden = false;
        shell.querySelector(".network-key-center").hidden = !data.centers?.length;
        ranking.hidden = false;
        ranking.querySelector("p").textContent = data.amountLabel;
    }
    legend.hidden = !data.purchaseFrequency;
    const periods = data.timeline;
    const maxAmount = Math.max(1, ...periods.flatMap(period =>
        period.categories.filter(Boolean).map(row => Math.abs(row.amount))));
    const maxWins = periods.reduce((maximum, period) => Math.max(maximum, ...period.suppliers), 1);
    const integer = new Intl.NumberFormat("it-IT", data.landing ? { useGrouping: "always" } : {});
    const compactAmount = new Intl.NumberFormat("it-IT", { notation: "compact", maximumFractionDigits: 2 });
    const euro = new Intl.NumberFormat("it-IT", { style: "currency", currency: "EUR" });
    scrubber.max = periods.length;
    const events = new AbortController();
    const on = (target, type, callback, options) =>
        target.addEventListener(type, callback, { ...options, signal: events.signal });

    function element(tag, attributes = {}, title) {
        const node = document.createElementNS(namespace, tag);
        for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
        if (title) {
            const caption = document.createElementNS(namespace, "title");
            caption.textContent = title;
            node.append(caption);
        }
        return node;
    }

    const categories = data.categories.map((row, index) => {
        if (data.purchaseFrequency) {
            const item = document.createElement("li");
            const swatch = document.createElement("span");
            swatch.style.backgroundColor = row.color;
            item.append(swatch, row.category);
            legend.append(item);
        }
        return {
            ...row,
            categoryIndex: index,
            selection: { kind: "category", key: row.category },
            mark: element("circle", {
                "stroke-width": 1, "data-category": index,
            }, row.category),
        };
    });
    const suppliers = data.suppliers.map((row, index) => {
        return {
            ...row,
            supplierIndex: index,
            selection: { kind: "awardee", key: row.key },
            mark: element("circle", { fill: data.landing ? "var(--network-supplier)" : "#64748b", "data-supplier": index }, row.name),
        };
    });
    const centers = (data.centers ?? []).map((row, index) => {
        return {
            ...row,
            centerIndex: index,
            selection: { kind: "cost_center", key: row.name },
            mark: element("circle", { fill: data.landing ? "var(--network-center)" : "#7551b5", "data-center": index }, row.name),
        };
    });
    const nodes = [...suppliers, ...centers, ...categories];
    const edges = data.edges.map(({ category, supplier, wins }) => ({
        source: categories[category],
        target: suppliers[supplier],
        lots: wins,
        mark: element("line", { class: "network-link" }, categories[category].category),
    }));
    const centerEdges = (data.centerEdges ?? []).map(({ center, kind, target, lots }) => ({
        source: centers[center],
        target: (kind === "category" ? categories : suppliers)[target],
        lots,
        mark: element("line", { class: "network-link network-center-link" }, centers[center].name),
    }));
    const allEdges = [...edges, ...centerEdges];
    const nodeGroups = { center: centers, category: categories, supplier: suppliers };
    const focusTargets = data.analysisFocus?.length ? data.analysisFocus : data.focus ? [data.focus] : [];
    const focused = focusTargets.map(({ kind, index }) => nodeGroups[kind][index]);
    graph.replaceChildren(...allEdges.map(edge => edge.mark), ...nodes.map(node => node.mark));

    const page = parentElement.ownerDocument;
    const previousView = data.purchaseFrequency ? undefined : page[viewKey];
    let { yaw = 0, pitch = 0, zoom = 1, panX = 0, panY = 0 } = previousView ?? {};
    let rankingExpanded = previousView?.rankingExpanded ?? false;
    if (previousView) rotation.value = previousView.rotation;
    const restoredSelection = nodes.find(({ selection }) =>
        selection.kind === data.selection?.kind && selection.key === data.selection?.key);
    let drag = null, frame = 0, highlighted = null, selected = null;
    let quarter = 0, timer = null;

    function showPurchaseDetails() {
        if (!data.purchaseFrequency) return;
        purchaseDetails.hidden = !selected;
        purchaseDetails.replaceChildren();
        if (!selected) return;
        const label = quarter ? periods[quarter - 1].label : null;
        const selectionIsFamily = selected.categoryIndex !== undefined;
        const matches = data.purchaseLots.filter(lot => (!label || lot.period === label) &&
            (selectionIsFamily ? lot.family === selected.category : lot.supplier === selected.name));
        if (!matches.length) return;

        const counts = new Map();
        const list = document.createElement("ul");
        for (const lot of matches) {
            const related = selectionIsFamily ? lot.supplier : lot.family;
            if (related) counts.set(related, (counts.get(related) ?? 0) + 1);
            const item = document.createElement("li");
            item.textContent = `${lot.cig} · ${lot.title}`;
            list.append(item);
        }
        const related = document.createElement("p");
        if (counts.size) {
            const label = selectionIsFamily ? "Fornitori" : "Famiglie";
            related.textContent = `${label}: ${[...counts].sort((a, b) => b[1] - a[1])
                .map(([name, count]) => `${name} (${integer.format(count)})`).join(" · ")}`;
        }
        purchaseDetails.append(related, list);
    }

    function showTrend() {
        details.textContent = selected?.summary ?? "";
        details.hidden = !selected;
        showPurchaseDetails();
        trend.hidden = !selected || periods.length === 0;
        if (trend.hidden) return;

        if (data.detail && selected === restoredSelection) {
            const indices = data.detail.indices;
            if (!indices.length) {
                trendLabel.textContent = "Nessun trimestre del dettaglio corrisponde ai filtri attuali.";
                trendPlot.setAttribute("hidden", "");
                return;
            }
            const plots = data.detail.series.map(({ metric, kind, values }) => {
                const monetary = metric === "lot_amount";
                const linked = selected.supplierIndex !== undefined;
                return {
                    kind, monetary,
                    label: monetary ? (linked ? "Valore dei lotti collegati" : "Valore dei lotti")
                        : (linked ? "Lotti collegati" : "Numero di lotti"),
                    unit: monetary ? "Valore (€)" : "Lotti",
                    series: values.map(value => value === null ? null : {
                        value, text: (monetary ? euro : integer).format(value),
                    }),
                };
            });
            trendLabel.textContent = plots.map(plot => plot.label).join(" · ") +
                (selected.supplierIndex !== undefined && plots.some(plot => plot.monetary)
                    ? " · Importi integrali dei lotti, anche con più aggiudicatari" : "");
            renderTrend(indices.map(index => periods[index]), plots, indices.indexOf(quarter - 1), true);
            return;
        }

        const category = selected.categoryIndex;
        const center = selected.centerIndex;
        const label = center !== undefined ? "Lotti pubblicati per trimestre"
            : category === undefined ? "Lotti aggiudicati per trimestre" : data.amountLabel;
        trendLabel.textContent = label;
        const series = periods.map(period => {
            if (center !== undefined) {
                const lots = period.centers[center];
                return { value: lots, text: integer.format(lots) };
            }
            if (category === undefined) {
                const wins = period.suppliers[selected.supplierIndex];
                return period.coverage.linked || (data.purchaseFrequency && !period.coverage.lots)
                    ? { value: wins, text: integer.format(wins) } : null;
            }
            const row = period.categories[category];
            if (data.purchaseFrequency && !row) return { value: 0, text: "0" };
            return row?.reported ? { value: row.amount, text: row.amount_label } : null;
        });
        const monetary = category !== undefined && !data.purchaseFrequency;
        renderTrend(periods, [{
            label, series, monetary, kind: "line",
            unit: monetary ? "Importo (€)" : data.purchaseFrequency ? "Acquisti" : "Lotti",
        }], quarter - 1);
    }

    function renderTrend(timeline, plots, activeIndex, custom = false) {
        trendPlot.removeAttribute("hidden");
        const left = 64, right = plots.length === 2 ? 416 : 460, top = 23, bottom = 115;
        const barCount = plots.filter(plot => plot.kind === "bar").length;
        const padding = barCount ? Math.min(24, (right - left) / timeline.length / 2) : 0;
        const x = index => timeline.length === 1 ? (left + right) / 2
            : left + padding + index * (right - left - 2 * padding) / (timeline.length - 1);
        const axisText = (text, x, y, anchor = "middle", className = "trend-tick") => {
            const node = element("text", { x, y, "text-anchor": anchor, class: className });
            node.textContent = text;
            return node;
        };
        const axes = [
            element("path", { d: `M${left},${top}V${bottom}H${right}`, class: "trend-axis" }),
            axisText(data.purchaseFrequency ? "Trimestre della serie" : "Trimestre di pubblicazione",
                (left + right) / 2, 151, "middle", "trend-axis-title"),
        ];
        const tickCount = Math.min(5, timeline.length);
        for (let tick = 0; tick < tickCount; tick += 1) {
            const index = Math.round(tick * (timeline.length - 1) / Math.max(1, tickCount - 1));
            axes.push(
                element("line", { x1: x(index), y1: bottom, x2: x(index), y2: bottom + 4, class: "trend-axis" }),
                axisText(timeline[index].label, x(index), 132, index === timeline.length - 1 && index > 0 ? "end" : "middle"),
            );
        }
        trendPlot.setAttribute("aria-label", plots.map(({ label, series }) => `${label}: ${series.map(
            (point, index) => `${timeline[index].label}: ${point?.text ?? "dato non disponibile"}`,
        ).join("; ")}`).join(". "));
        let barIndex = 0;
        const marks = plots.flatMap(({ series, monetary, kind, unit, label }, axis) => {
            const values = series.filter(Boolean).map(point => point.value);
            const minimum = Math.min(0, ...values), maximum = Math.max(0, ...values);
            const rawStep = (maximum - minimum) / 3 || 1;
            const magnitude = 10 ** Math.floor(Math.log10(rawStep));
            const step = Math.max(monetary ? 0.01 : 1, ([1, 2, 5, 10].find(value =>
                value >= rawStep / magnitude) ?? 10) * magnitude);
            const lowTick = Math.floor(minimum / step);
            const highTick = Math.ceil(maximum / step) || (lowTick === 0 ? 1 : 0);
            const y = value => bottom - (value / step - lowTick) * (bottom - top) / (highTick - lowTick);
            const style = custom ? (monetary ? " trend-value" : " trend-count") : "";
            const side = axis ? right : left;
            axes.push(axisText(unit, side, 13, axis ? "end" : "start", `trend-axis-title${style}`));
            if (axis) axes.push(element("line", { x1: right, x2: right, y1: top, y2: bottom, class: "trend-axis" }));
            for (let tick = lowTick; tick <= highTick; tick += 1) {
                const value = tick * step;
                axes.push(
                    element("line", { x1: axis ? right : left, y1: y(value), x2: axis ? right + 4 : right, y2: y(value),
                        class: axis || tick === 0 ? "trend-axis" : "trend-grid" }),
                    axisText((monetary ? compactAmount : integer).format(value), side + (axis ? 6 : -7),
                        y(value) + 4, axis ? "start" : "end", `trend-tick${style}`),
                );
            }
            if (kind === "bar") {
                const width = Math.min(18, padding * 1.4 / barCount);
                const offset = (barIndex++ - (barCount - 1) / 2) * (width + 1);
                return series.flatMap((point, index) => point ? [element("rect", {
                    x: x(index) + offset - width / 2, y: Math.min(y(point.value), y(0)), width,
                    height: Math.max(1, Math.abs(y(0) - y(point.value))), class: `trend-bar${style}`,
                }, `${timeline[index].label} · ${label}: ${point.text}`)] : []);
            }
            const path = series.map((point, index) => point
                ? `${series[index - 1] ? "L" : "M"}${x(index)},${y(point.value)}` : "").join(" ");
            return [
                element("path", { d: path, class: `trend-line${style}` }),
                ...series.flatMap((point, index) => point ? [element("circle", {
                    cx: x(index), cy: y(point.value), r: index === activeIndex ? 4 : 2.5, class: `trend-point${style}`,
                }, `${timeline[index].label} · ${label}: ${point.text}`)] : []),
            ];
        });
        trendPlot.replaceChildren(
            ...axes,
            ...marks.filter(mark => mark.tagName === "rect"),
            ...(activeIndex >= 0 ? [element("line", { x1: x(activeIndex), y1: top, x2: x(activeIndex), y2: bottom,
                class: "trend-quarter" })] : []),
            ...marks.filter(mark => mark.tagName !== "rect"),
        );
    }

    function showQuarter(index) {
        quarter = index;
        saveView();
        const period = periods[index - 1];
        const label = period?.label ?? "Tutti i periodi";
        const coverage = period?.coverage ?? data.coverage;
        scrubber.value = index;
        scrubber.setAttribute("aria-valuetext", label);
        periodLabel.textContent = label;
        coverageLabel.textContent = coverage.lots
            ? `${integer.format(coverage.lots)} lotti · Aggiudicatario collegato: ${integer.format(coverage.linked)} · Importo di aggiudicazione disponibile: ${integer.format(coverage.reported)}`
            : "Nessun lotto pubblicato nel trimestre con i filtri attuali.";

        for (const node of categories) {
            const row = period ? period.categories[node.categoryIndex] : node;
            const area = row ? (period ? 2400 * Math.abs(row.amount) / maxAmount || 28 : row.area) : 0;
            updateBubble(node, Boolean(row), area);
            if (row) {
                node.mark.setAttribute("fill", row.amount === 0 ? "none" : node.color);
                node.mark.setAttribute("stroke", row.amount === 0
                    ? (data.landing ? "var(--network-supplier)" : "#758398") : "#ffffff");
                node.summary = `${node.category} · ${data.amountLabel}: ${row.amount_label}`;
                if (!data.purchaseFrequency) {
                    node.summary += ` · Lotti: ${row.lots} · Con importo: ${row.reported}`;
                }
            } else {
                node.summary = `${node.category} · Nessun lotto nel trimestre`;
            }
            node.mark.firstChild.textContent = node.summary;
        }
        for (const node of suppliers) {
            const wins = period ? period.suppliers[node.supplierIndex] : node.wins;
            const area = period ? 460 * wins / maxWins : node.area;
            updateBubble(node, wins > 0, area);
            const label = wins ? `Lotti aggiudicati: ${wins}` : "Nessun lotto collegato nel trimestre";
            node.summary = `${node.name} · ${label}`;
            node.mark.firstChild.textContent = node.summary;
        }
        for (const node of centers) {
            const lots = period ? period.centers[node.centerIndex] : node.lots;
            const area = 36 + (node.area - 36) * lots / node.lots;
            updateBubble(node, lots > 0, area);
            node.summary = `${node.name} · Lotti pubblicati: ${integer.format(lots)}`;
            node.mark.firstChild.textContent = node.summary;
        }
        for (const [index, edge] of allEdges.entries()) {
            const counts = index < edges.length ? period?.edges : period?.centerEdges;
            const lots = counts ? counts[index < edges.length ? index : index - edges.length] : edge.lots;
            edge.visible = lots > 0;
            if (data.landing) edge.mark.classList.toggle("network-inactive", !edge.visible);
            else edge.mark.style.display = edge.visible ? "" : "none";
            edge.mark.firstChild.textContent = `${edge.source.name ?? edge.source.category} · ${edge.target.name ?? edge.target.category}\nLotti collegati: ${integer.format(lots)}`;
        }
        if (data.landing) showRanking(period);
        highlight(selected, true);
        showTrend();
    }

    function updateBubble(node, visible, area) {
        node.visible = visible;
        node.mark.setAttribute("r", Math.sqrt((visible ? area : 0) / Math.PI));
        if (data.landing) node.mark.classList.toggle("network-inactive", !visible);
        else node.mark.style.display = visible ? "" : "none";
    }

    function showRanking(period) {
        const ranked = categories.filter(node => node.visible).map(node => ({
            node, row: period ? period.categories[node.categoryIndex] : node,
        })).sort((a, b) => b.row.amount - a.row.amount);
        const visible = rankingExpanded ? ranked : ranked.slice(0, initialCategoryCount);
        rankingList.replaceChildren(...visible.map(({ node, row }) => {
            const item = document.createElement("li");
            const button = document.createElement("button");
            button.type = "button";
            button.dataset.category = node.categoryIndex;
            button.setAttribute("aria-pressed", node === selected);
            const swatch = document.createElement("span");
            if (row.amount === 0) swatch.className = "network-swatch-empty";
            else swatch.style.backgroundColor = node.color;
            const name = document.createElement("span");
            name.className = "network-ranking-name";
            name.textContent = node.category;
            const amount = document.createElement("strong");
            amount.textContent = row.amount_label;
            button.append(swatch, name, amount);
            item.append(button);
            return item;
        }));
        rankingList.hidden = ranked.length === 0;
        rankingToggle.hidden = ranked.length <= initialCategoryCount;
        rankingToggle.setAttribute("aria-expanded", rankingExpanded);
        rankingToggle.textContent = rankingExpanded ? "Mostra meno" : "Mostra altri";
        ranking.querySelector("h3").textContent = ranked.length
            ? (rankingExpanded ? "Categorie di spesa" : "Categorie principali")
            : "Nessuna categoria nel trimestre";
    }

    function pause() {
        if (timer !== null) clearInterval(timer);
        timer = null;
        play.textContent = "Riproduci";
    }

    play.disabled = periods.length === 0;
    on(play, "click", () => {
        if (timer !== null) {
            pause();
            return;
        }
        if (quarter === 0 || quarter === periods.length) showQuarter(1);
        if (quarter === periods.length) return;
        play.textContent = "Pausa";
        timer = setInterval(() => {
            showQuarter(quarter + 1);
            if (quarter === periods.length) pause();
        }, 1200);
    });
    on(scrubber, "input", () => {
        pause();
        showQuarter(Number(scrubber.value));
    });

    function render() {
        frame = 0;
        const bounds = graph.getBoundingClientRect();
        const width = Math.max(bounds.width, 1);
        const height = Math.max(bounds.height, 1);
        graph.setAttribute("viewBox", `0 0 ${width} ${height}`);
        const scale = Math.min(width, height) * 0.44 * zoom;
        const [cy, sy, cp, sp, cr, sr] = [Math.cos(yaw), Math.sin(yaw), Math.cos(pitch),
            Math.sin(pitch), Math.cos(rotation.value * radians), Math.sin(rotation.value * radians)];

        function project(node) {
            const x = node.x * cy + node.z * sy;
            const y = node.y * cp - (node.z * cy - node.x * sy) * sp;
            node.screenX = width / 2 + panX + scale * (x * cr - y * sr);
            node.screenY = height / 2 + panY + scale * (x * sr + y * cr);
            node.mark.setAttribute("cx", node.screenX);
            node.mark.setAttribute("cy", node.screenY);
        }

        nodes.forEach(project);
        for (const { source, target, mark } of allEdges) {
            mark.setAttribute("x1", source.screenX);
            mark.setAttribute("y1", source.screenY);
            mark.setAttribute("x2", target.screenX);
            mark.setAttribute("y2", target.screenY);
        }
        degrees.textContent = `${rotation.value}°`;
    }

    function redraw() {
        saveView();
        if (!frame) frame = requestAnimationFrame(render);
    }

    function saveView() {
        if (!data.purchaseFrequency) {
            page[viewKey] = {
                yaw, pitch, zoom, panX, panY, rankingExpanded, rotation: rotation.value,
                quarter: periods[quarter - 1]?.label,
            };
        }
    }

    function hitTest(event) {
        const { category, supplier, center } = event.target.dataset ?? {};
        if (category !== undefined) return categories[category];
        if (supplier !== undefined) return suppliers[supplier];
        if (center !== undefined) return centers[center];
        // Most one-lot suppliers have a tiny visible radius. Allow a 6px hit target.
        const bounds = graph.getBoundingClientRect();
        const x = event.clientX - bounds.left;
        const y = event.clientY - bounds.top;
        let closest = null, distance = 6 ** 2;
        for (const node of nodes) {
            if (!node.visible) continue;
            const candidate = (node.screenX - x) ** 2 + (node.screenY - y) ** 2;
            if (candidate < distance) {
                closest = node;
                distance = candidate;
            }
        }
        return closest;
    }

    function highlight(node = selected, refresh = false) {
        if (!refresh && node === highlighted) return;
        highlighted = node;
        for (const button of rankingList.querySelectorAll("button")) {
            button.setAttribute("aria-pressed", categories[button.dataset.category] === selected);
        }
        const activeFocus = new Set(focused.filter(candidate => candidate.visible));
        const related = new Set([...activeFocus, node]);
        for (const { source, target, mark, visible } of allEdges) {
            const connected = activeFocus.has(source) || activeFocus.has(target);
            const hovered = source === node || target === node;
            mark.classList.toggle("highlighted", hovered);
            mark.classList.toggle("network-focused-link", connected);
            mark.classList.toggle("network-muted", activeFocus.size > 0 && !connected && !hovered);
            if (visible && (connected || hovered)) {
                related.add(source);
                related.add(target);
            }
        }
        if (focused.length) {
            for (const candidate of nodes) {
                candidate.mark.classList.toggle("network-muted", activeFocus.size > 0 && !related.has(candidate));
                candidate.mark.classList.toggle("network-focus-node", activeFocus.has(candidate));
            }
        }
    }

    function select(node, notify = true) {
        const changed = selected !== node;
        selected?.mark.classList.remove("selected-node");
        selected = node;
        selected?.mark.classList.add("selected-node");
        highlight(selected, changed);
        showTrend();
        if (changed && notify && !data.purchaseFrequency) {
            setStateValue("selection", node?.selection ?? null);
        }
    }

    on(graph, "pointerdown", event => {
        if (!event.isPrimary || event.button !== 0) return;
        drag = {
            id: event.pointerId, x: event.clientX, y: event.clientY, pan: event.shiftKey,
            node: hitTest(event), moved: false,
        };
        graph.focus({ preventScroll: true });
        graph.setPointerCapture(event.pointerId);
    });
    on(graph, "pointermove", event => {
        if (!drag) {
            highlight(selected ?? hitTest(event));
            return;
        }
        if (event.pointerId !== drag.id) return;
        const dx = event.clientX - drag.x;
        const dy = event.clientY - drag.y;
        if (!drag.moved && Math.hypot(dx, dy) < 4) return;
        drag.moved = true;
        graph.classList.add("dragging");
        if (drag.pan) {
            panX += dx;
            panY += dy;
        } else {
            yaw += dx * 0.008;
            pitch -= dy * 0.008;
        }
        drag.x = event.clientX;
        drag.y = event.clientY;
        redraw();
    });
    for (const type of ["pointerup", "pointercancel", "lostpointercapture"]) {
        on(graph, type, event => {
            if (drag?.id !== event.pointerId) return;
            if (type === "pointerup" && !drag.moved && !drag.pan) select(drag.node);
            drag = null;
            graph.classList.remove("dragging");
        });
    }
    on(graph, "pointerleave", () => highlight());
    on(ranking, "focusin", pause);
    on(rankingToggle, "click", () => {
        pause();
        rankingExpanded = !rankingExpanded;
        saveView();
        showRanking(periods[quarter - 1]);
        if (rankingExpanded) rankingList.querySelectorAll("button")[initialCategoryCount]?.focus();
    });
    on(rankingList, "click", event => {
        const button = event.target.closest("button");
        if (button) {
            const node = categories[button.dataset.category];
            select(selected === node ? null : node);
        }
    });
    on(graph, "wheel", event => {
        event.preventDefault();
        zoom = Math.max(0.65, Math.min(4, zoom * Math.exp(-event.deltaY * 0.0015)));
        redraw();
    }, { passive: false });
    on(graph, "keydown", event => {
        if (event.key === "Escape") select(null);
        const directions = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] };
        const direction = directions[event.key];
        if (!direction) return;
        event.preventDefault();
        yaw += direction[0] * 5 * radians;
        pitch += direction[1] * 5 * radians;
        redraw();
    });
    on(rotation, "input", redraw);
    on(reset, "click", () => {
        select(null);
        yaw = pitch = panX = panY = 0;
        zoom = 1;
        rotation.value = 0;
        redraw();
    });

    const observer = new ResizeObserver(redraw);
    observer.observe(graph);
    showQuarter(periods.findIndex(period => period.label === previousView?.quarter) + 1);
    if (restoredSelection) select(restoredSelection, false);
    render();
    return () => {
        pause();
        events.abort();
        observer.disconnect();
        if (frame) cancelAnimationFrame(frame);
        graph.replaceChildren();
        legend.replaceChildren();
        details.hidden = true;
        details.textContent = "";
        trend.hidden = true;
        if (purchaseDetails) {
            purchaseDetails.replaceChildren();
            purchaseDetails.hidden = true;
        }
    };
}
