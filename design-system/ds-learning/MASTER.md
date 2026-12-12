# Design System Master File

> **LOGIC:** When building a specific page, first check `design-system/pages/[page-name].md`.
> If that file exists, its rules **override** this Master file.
> If not, strictly follow the rules below.

---

**Project:** ds-learning
**Generated:** 2026-11-30 19:25:45
**Category:** Citizen Science Platform

---

## Global Rules

### Color Palette

| Role | Hex | CSS Variable |
|------|-----|--------------|
| Primary | `#15803D` | `--color-primary` |
| On Primary | `#FFFFFF` | `--color-on-primary` |
| Secondary | `#22C55E` | `--color-secondary` |
| On Secondary | `#0F172A` | `--color-on-secondary` |
| Accent/CTA | `#D97706` | `--color-accent` |
| On Accent/CTA | `#000000` | `--color-on-accent` |
| Background | `#F0FDF4` | `--color-background` |
| Foreground | `#14532D` | `--color-foreground` |
| Card | `#FFFFFF` | `--color-card` |
| Card Foreground | `#14532D` | `--color-card-foreground` |
| Muted | `#E8F0F1` | `--color-muted` |
| Muted Foreground | `#475569` | `--color-muted-foreground` |
| Border | `#BBF7D0` | `--color-border` |
| Destructive | `#DC2626` | `--color-destructive` |
| On Destructive | `#FFFFFF` | `--color-on-destructive` |
| Ring | `#15803D` | `--color-ring` |

**Color Notes:** Discovery green + volunteer badge + data neutral

### Typography

- **Heading Font:** Exo
- **Body Font:** Roboto Mono
- **Mood:** science, technology, research, data, futuristic, precise
- **Google Fonts:** [Exo + Roboto Mono](https://fonts.googleapis.com/css2?family=Exo:wght@300;400;500;600;700&family=Roboto+Mono:wght@300;400;500;700&display=swap)

**CSS Import:**
```css
@import url('https://fonts.googleapis.com/css2?family=Exo:wght@300;400;500;600;700&family=Roboto+Mono:wght@300;400;500;700&display=swap');
```

### Spacing Variables

| Token | Value | Usage |
|-------|-------|-------|
| `--space-xs` | `4px` / `0.25rem` | Tight gaps |
| `--space-sm` | `8px` / `0.5rem` | Icon gaps, inline spacing |
| `--space-md` | `16px` / `1rem` | Standard padding |
| `--space-lg` | `24px` / `1.5rem` | Section padding |
| `--space-xl` | `32px` / `2rem` | Large gaps |
| `--space-2xl` | `48px` / `3rem` | Section margins |
| `--space-3xl` | `64px` / `4rem` | Hero padding |

### Shadow Depths

| Level | Value | Usage |
|-------|-------|-------|
| `--shadow-sm` | `0 1px 2px rgba(0,0,0,0.05)` | Subtle lift |
| `--shadow-md` | `0 4px 6px rgba(0,0,0,0.1)` | Cards, buttons |
| `--shadow-lg` | `0 10px 15px rgba(0,0,0,0.1)` | Modals, dropdowns |
| `--shadow-xl` | `0 20px 25px rgba(0,0,0,0.15)` | Hero images, featured cards |

---

## Component Specs

### Buttons

```css
/* Primary Button */
.btn-primary {
  background: #D97706;
  color: #000000;
  padding: 12px 24px;
  border-radius: 8px;
  font-weight: 600;
  transition: all 200ms ease;
  cursor: pointer;
}

.btn-primary:hover {
  opacity: 0.9;
  transform: translateY(-1px);
}

/* Secondary Button */
.btn-secondary {
  background: transparent;
  color: #15803D;
  border: 2px solid #15803D;
  padding: 12px 24px;
  border-radius: 8px;
  font-weight: 600;
  transition: all 200ms ease;
  cursor: pointer;
}
```

### Cards

```css
.card {
  background: #F0FDF4;
  border-radius: 12px;
  padding: 24px;
  box-shadow: var(--shadow-md);
  transition: all 200ms ease;
  cursor: pointer;
}

.card:hover {
  box-shadow: var(--shadow-lg);
  transform: translateY(-2px);
}
```

### Inputs

```css
.input {
  padding: 12px 16px;
  border: 1px solid #E2E8F0;
  border-radius: 8px;
  font-size: 16px;
  transition: border-color 200ms ease;
}

.input:focus {
  border-color: #15803D;
  outline: none;
  box-shadow: 0 0 0 3px #15803D20;
}
```

### Modals

```css
.modal-overlay {
  background: rgba(0, 0, 0, 0.5);
  backdrop-filter: blur(4px);
}

.modal {
  background: white;
  border-radius: 16px;
  padding: 32px;
  box-shadow: var(--shadow-xl);
  max-width: 500px;
  width: 90%;
}
```

---

## Style Guidelines

**Style:** Organic Biophilic

**Keywords:** Nature, organic shapes, green, sustainable, rounded, flowing, wellness, earthy, natural textures

**Best For:** Wellness apps, sustainability brands, eco products, health apps, meditation, organic food brands

**Key Effects:** Rounded corners (16-24px), organic curves (border-radius variations), natural shadows, flowing SVG shapes

### Page Pattern

**Pattern Name:** Scroll-Triggered Storytelling

- **Conversion Strategy:** Keep the narrative understandable without scroll-driven effects. Use progress indicator. Mobile: simplify animations. Keep DOM reading order complete; disable parallax and scroll-scrub under reduced motion. Pause scroll animation when offscreen or hidden and render each chapter in its final readable state under reduced motion.
- **CTA Placement:** End of each chapter (mini) + Final climax CTA
- **Section Order:** Intro hook > Chapter 1 (problem) > Chapter 2 (journey) > Chapter 3 (solution) > Climax CTA

---

## Anti-Patterns (Do NOT Use)

- ❌ No progress feedback
- ❌ reward-less contributions

### Additional Forbidden Patterns

- ❌ **Emojis as icons** — Use SVG icons (Heroicons, Lucide, Simple Icons)
- ❌ **Missing cursor:pointer** — All clickable elements must have cursor:pointer
- ❌ **Layout-shifting hovers** — Avoid scale transforms that shift layout
- ❌ **Low contrast text** — Maintain 4.5:1 minimum contrast ratio
- ❌ **Instant state changes** — Always use transitions (150-300ms)
- ❌ **Invisible focus states** — Focus states must be visible for a11y

---

## Pre-Delivery Checklist

Before delivering any UI code, verify:

- [ ] No emojis used as icons (use SVG instead)
- [ ] All icons from consistent icon set (Heroicons/Lucide)
- [ ] `cursor-pointer` on all clickable elements
- [ ] Hover states with smooth transitions (150-300ms)
- [ ] Light mode: text contrast 4.5:1 minimum
- [ ] Focus states visible for keyboard navigation
- [ ] `prefers-reduced-motion` respected
- [ ] Responsive: 375px, 768px, 1024px, 1440px
- [ ] No content hidden behind fixed navbars
- [ ] No horizontal scroll on mobile

---

## Project adaptation (ds_learning, Streamlit): these rules override the generated sections above

The generated profile ("Organic Biophilic", green, Roboto Mono body) did not fit a technical
self-study course: a monospace body hurts long reading and green clashes with the chart palette.
Targeted searches (`--domain color` "Knowledge Base/Documentation", `--domain typography`
"Minimal Swiss" / "Developer Mono", `--domain ux` contrast, line-length, focus, reduced-motion) were used instead.

- **Mood:** precise, calm, content-first. Domain: technical education. Motion: none beyond Streamlit defaults.
- **One accent:** `primary #0067A3`. Neutrals carry the weight: text `#1E293B`, muted `#475569`,
  border `#CBD5E1`, surfaces `#FFFFFF` / `#F8FAFC` / `#F1F5F9`. Status: built `#166534` on `#DCFCE7`,
  planned `#475569` on `#EEF2F6`. Source of truth: `dslearn/ui.py` `TOKENS`, mirrored in `.streamlit/config.toml`.
- **Type:** system sans stack (Inter, Segoe UI, Helvetica Neue, Arial), code in Cascadia Mono / Consolas.
  Base 16px, line-height 1.6, prose max 78ch, h1 2.4rem (hero 2.75rem).
- **Charts:** `dslearn.plotting.use_style()`; default cycle = Okabe-Ito, same hexes and order as
  `dslearn.live_eq.PARAM_COLORS`, so a symbol colour in a formula matches its line on the chart.
  Orange `#E69F00` and sky blue `#56B4E9` are under 3:1 on white: use them for fills or with a label.
- **Gate:** `python scripts/ui_contrast_check.py` (all text pairs must be at least 4.5:1, exit 1 otherwise).
  Screenshots: `python scripts/ui_screenshot.py http://localhost:8502 design-system/ds-learning/screens home= m07=linear_regression`.
- **Never:** emoji as icons or bullets (use text badges such as `:blue-badge[Concept]`), a coloured border on
  one side only, raw hex in page code (use `PARAM_COLORS` / `color(i)` / `TOKENS`), colour alone for status.

## How to apply the UI standard to a new page (app/pages/NN_topic.py)

1. Name the file `NN_topic.py` where `NN` is the module number in `dslearn/course_map.py`. `app/Home.py`
   files it under its block in the sidebar automatically, and Home's block cards and finder count it as built.
2. Imports, next to the other dslearn imports:
   `from dslearn.ui import module_nav, page_header  # noqa: E402`
   (optional: `key_formula, step_card, callout`).
3. Replace `st.title(...)` with `page_header("mNN_module_id", "mNN Topic explorer")`. It injects the theme,
   shows the block / module position, schedule and prerequisite chips, and keeps one h1.
   Optional arguments: `block=`, `est_time="45 min"`, `prerequisites=["m07_linear_regression"]`, `summary=`.
4. Keep the page pattern: *What is this?* expander, trace (`render_trace`), *How to use this page* tour,
   sliders, live equation (`live_equation`, `param_legend`), charts via `new_figure` / `use_style`.
5. Use `key_formula(latex, caption)` for the one formula the learner must remember, and
   `with step_card("Raise the noise", 1): ...` for numbered experiments.
6. Status boxes: `st.info/success/warning` (or `callout(kind, text)`); the text must say the result in words.
7. Last line of the page: `module_nav("mNN_module_id")` (previous / next built module).
8. Even without steps 2-7 the global CSS still applies, because `render_trace`, `live_equation`,
   `param_legend`, `use_style` and `new_figure` all call `apply_theme()`.
9. Verify: AppTest of the page at defaults gives 0 exceptions, and `scripts/ui_contrast_check.py` exits 0.
