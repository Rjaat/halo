"""Seeded, deterministic generator of (messy page text, schema family, gold JSON).

This is the eval GENERATOR the judges use for fresh items: new seed -> new
pages/templates/domains, same distribution. Gold is always recoverable from
the rendered text (values appear verbatim; numbers use separator formatting;
enum values appear as human phrases).

CLI:
    python3 -m extractkit.generator --seed 123 --n 200 --out data/eval_s123.jsonl
"""
from __future__ import annotations

import argparse
import json
import random

from .schemas import CURRENCIES, FAMILIES

# ---------------------------------------------------------------- word banks
_ADJ = ["Aurora", "Vertex", "Nimbus", "Pulse", "Orbit", "Cedar", "Quartz", "Zephyr", "Lumen", "Titan"]
_NOUN = ["Headphones", "Espresso Machine", "Desk Lamp", "Backpack", "Keyboard", "Blender", "Monitor", "Jacket", "Sneakers", "Watch"]
_BRAND = ["Nordik", "Kappa Labs", "Brightline", "Vantaro", "Oak & Ore", "Pixelmint", "Helios Goods", "TerraNine"]
_SPEC_BY_KEY = {
    "Weight": ["1.2 kg", "850 g", "2.4 kg", "310 g"],
    "Battery": ["18 hours", "30 hours", "12 hours"],
    "Warranty": ["2 years", "1 year", "3 years"],
    "Material": ["aluminum", "stainless steel", "recycled plastic", "organic cotton"],
    "Connectivity": ["Bluetooth 5.3", "Wi-Fi 6", "USB-C"],
    "Capacity": ["750 ml", "1.5 L", "500 ml"],
    "Color": ["matte black", "silver", "forest green", "sand"],
    "Dimensions": ["30 x 20 x 10 cm", "15 x 10 x 5 cm", "42 x 28 x 12 cm"],
}
_SPEC_KEYS = list(_SPEC_BY_KEY)
_AVAIL_PHRASE = {"in_stock": "In Stock", "out_of_stock": "Out of Stock", "preorder": "Available for Preorder"}
_AVAIL_PHRASES = {
    "in_stock": ["In stock", "in stock and ready to ship", "Currently in stock", "In stock as of this morning"],
    "out_of_stock": ["Out of stock", "currently unavailable", "Sold out — out of stock", "Out of stock at the moment"],
    "preorder": ["Available for preorder", "open for preorder", "Preorder now — available for preorder"],
}
_CURRENCY_SYM = {"USD": "$", "EUR": "€", "GBP": "£", "INR": "₹"}

_JOB_TITLES = ["Backend Engineer", "Data Analyst", "ML Engineer", "Product Designer", "DevOps Engineer", "QA Engineer", "Frontend Engineer", "Technical Writer"]
_COMPANIES = ["Cloudbridge", "Ferrostal", "Maplewave", "Quantivo", "Greenloop", "Bitharbor", "Solstice AI", "Rivermark"]
_CITIES = ["Berlin", "Austin", "Bengaluru", "Toronto", "Amsterdam", "Pune", "Lisbon", "Chicago", "Remote"]
_REQS = [
    "3+ years with Python", "Experience with PostgreSQL", "Familiarity with Docker",
    "Strong SQL skills", "Knowledge of REST APIs", "Experience with CI/CD pipelines",
    "Comfortable working in a team", "Good written English", "Experience with React",
    "Understanding of distributed systems", "Familiarity with Kubernetes", "Experience with pandas",
]
_EMPLOY_PHRASE = {"full_time": "Full-time", "part_time": "Part-time", "contract": "Contract", "internship": "Internship"}

_RECIPE_BASE = ["Pasta", "Curry", "Soup", "Stir Fry", "Salad", "Stew", "Omelette", "Fried Rice"]
_RECIPE_STYLE = ["Garlic", "Lemon", "Spicy", "Creamy", "Roasted", "Ginger", "Tomato Basil", "Coconut"]
_INGREDIENTS = [
    "200 g pasta", "2 tbsp olive oil", "3 cloves garlic", "1 onion", "400 g canned tomatoes",
    "1 tsp salt", "1/2 tsp black pepper", "100 g parmesan", "2 eggs", "1 cup rice",
    "200 ml coconut milk", "1 tbsp soy sauce", "1 bell pepper", "150 g mushrooms",
    "1 tsp cumin", "200 g chickpeas", "1 lemon", "100 g spinach",
]
_STEP_TEMPLATES = [
    "Bring a large pot of salted water to a boil.",
    "Heat the oil in a pan over medium heat.",
    "Saute the garlic and onion until soft.",
    "Add the tomatoes and simmer for 10 minutes.",
    "Cook the pasta until al dente, then drain.",
    "Combine everything and toss well.",
    "Season with salt and pepper to taste.",
    "Serve hot, topped with parmesan.",
    "Let the mixture rest for 5 minutes.",
    "Whisk the eggs in a bowl until smooth.",
    "Stir in the coconut milk and curry paste.",
    "Bake for 20 minutes at 180 C.",
]
_BOILER = [
    "Home / Shop / Deals / Cart (0)",
    "We use cookies to improve your experience. Accept all cookies.",
    "Sign up for our newsletter and get 10% off your first order.",
    "Free shipping on orders over $50. Returns within 30 days.",
    "You may also like: {other}",
    "Customer reviews (128) · Write a review · Share",
    "Skip to main content · Search · Menu",
]


def _fmt_money(rng: random.Random, value: float, currency: str) -> str:
    sym = _CURRENCY_SYM[currency]
    style = rng.randrange(4)
    if style == 1 and value != int(value):
        style = 0  # never render away precision the gold record keeps
    if style == 0:
        s = f"{value:,.2f}"
    elif style == 1:
        s = f"{value:,.0f}"
    elif style == 2:  # european decimal comma
        s = f"{value:,.2f}".replace(",", "#").replace(".", ",").replace("#", ".")
    else:
        s = f"{value:.2f}"
    return f"{sym}{s}" if currency != "EUR" else f"{s} {sym}"


def _make_product(rng: random.Random) -> dict:
    name = f"{rng.choice(_BRAND)} {rng.choice(_ADJ)} {rng.choice(_NOUN)} {rng.randrange(100, 999)}"
    has_price = rng.random() < 0.9
    currency = rng.choice(CURRENCIES)
    price = round(rng.uniform(9, 1999), 2) if has_price else None
    if price is not None and rng.random() < 0.3:
        price = float(round(price))  # whole-unit prices render without decimals
    availability = rng.choice(["in_stock", "in_stock", "out_of_stock", "preorder"]) if rng.random() < 0.9 else None
    specs = {}
    for k in rng.sample(_SPEC_KEYS, rng.randrange(2, 5)):
        specs[k] = rng.choice(_SPEC_BY_KEY[k])
    return {"name": name, "price": price, "currency": currency if has_price else None,
            "availability": availability, "specs": specs}


def _make_job(rng: random.Random) -> dict:
    title = rng.choice(_JOB_TITLES)
    company = rng.choice(_COMPANIES)
    location = rng.choice(_CITIES) if rng.random() < 0.9 else None
    has_salary = rng.random() < 0.7
    hourly = has_salary and rng.random() < 0.25
    if hourly:
        lo = rng.randrange(20, 90)
        hi = lo + rng.randrange(5, 40)
        period = "hourly"
    else:
        lo = rng.randrange(30, 120) * 1000
        hi = lo + rng.randrange(10, 60) * 1000
        period = "annual"
    employment = rng.choice(list(_EMPLOY_PHRASE)) if rng.random() < 0.85 else None
    reqs = rng.sample(_REQS, rng.randrange(3, 6))
    return {"title": title, "company": company, "location": location,
            "salary_min": float(lo) if has_salary else None,
            "salary_max": float(hi) if has_salary else None,
            "salary_currency": rng.choice(CURRENCIES) if has_salary else None,
            "salary_period": period if has_salary else None,
            "employment_type": employment, "requirements": reqs}


def _make_recipe(rng: random.Random) -> dict:
    name = f"{rng.choice(_RECIPE_STYLE)} {rng.choice(_RECIPE_BASE)}"
    ingredients = rng.sample(_INGREDIENTS, rng.randrange(5, 9))
    steps = rng.sample(_STEP_TEMPLATES, rng.randrange(4, 7))
    time_minutes = rng.randrange(10, 90) if rng.random() < 0.85 else None
    servings = rng.randrange(1, 7) if rng.random() < 0.8 else None
    return {"name": name, "ingredients": ingredients, "steps": steps,
            "time_minutes": time_minutes, "servings": servings}


def _make_financial(rng: random.Random) -> dict:
    ends = ["2026-03-31", "2026-06-30", "2026-09-30", "2026-12-31",
            "2025-09-30", "2025-12-31"]
    return {"period_end": rng.choice(ends),
            "revenue": round(rng.uniform(500, 120000), 1),
            "net_income": round(rng.uniform(-2000, 30000), 1),
            "eps_diluted": round(rng.uniform(-2, 15), 2),
            "currency": "USD"}


_MAKERS = {"product": _make_product, "job": _make_job, "recipe": _make_recipe,
           "financial": _make_financial}


def _render_product(rng: random.Random, g: dict) -> str:
    """v2: price/availability buried in prose; distractor comparison items."""
    lines = [f"# {g['name']}", ""]
    intro = rng.choice([
        f"The {g['name']} is one of our most talked-about items this season.",
        f"Meet the {g['name']} — a customer favorite in its category.",
    ])
    if g["price"] is not None:
        money = _fmt_money(rng, g["price"], g["currency"])
        price_sent = rng.choice([
            f"Right now we're offering it at {money}.",
            f"The current ticket is {money}, while stock lasts.",
            f"You can pick it up for {money} today.",
        ])
    else:
        price_sent = "Price on request — contact the store for the current ticket."
    avail_sent = ""
    if g["availability"]:
        phrase = rng.choice(_AVAIL_PHRASES[g["availability"]])
        avail_sent = " " + rng.choice([f"{phrase}.", f"{phrase} at the time of writing."])
    lines.append(intro + " " + price_sent + avail_sent)
    lines += ["", "## Full specifications", ""]
    for k, v in g["specs"].items():
        lines.append(f"- **{k}**: {v}")
    lines += ["", "## Compare similar items", ""]
    for _ in range(rng.randrange(1, 3)):
        other = f"{rng.choice(_BRAND)} {rng.choice(_ADJ)} {rng.choice(_NOUN)} {rng.randrange(100, 999)}"
        lines.append(f"- {other} — {_fmt_money(rng, round(rng.uniform(9, 999), 2), rng.choice(CURRENCIES))}")
    return "\n".join(lines)


def _render_job(rng: random.Random, g: dict) -> str:
    """v2: facts in prose; requirements woven into sentences; bonus distractors."""
    lines = [f"# {g['title']} at {g['company']}", ""]
    parts = []
    if g["location"]:
        parts.append(f"This role is based in {g['location']}.")
    if g["employment_type"]:
        parts.append(f"The position is {_EMPLOY_PHRASE[g['employment_type']]}.")
    if g["salary_min"] is not None:
        unit = "per hour" if g.get("salary_period") == "hourly" else "per year"
        parts.append(
            f"Compensation ranges from {_fmt_money(rng, g['salary_min'], g['salary_currency'])} "
            f"to {_fmt_money(rng, g['salary_max'], g['salary_currency'])} {unit}."
        )
    else:
        parts.append("Compensation details are available on request.")
    lines.append(" ".join(parts))
    lines += ["", "## Must have", ""]
    reqs = g["requirements"]
    if len(reqs) >= 3:
        prose = f"We're looking for someone with {reqs[0]}, plus {reqs[1]}. You should also bring {reqs[2]}"
        if reqs[3:]:
            prose += ", along with " + ", ".join(reqs[3:])
        prose += "."
    else:
        prose = " ".join(reqs)
    lines.append(prose)
    bonus = [r for r in _REQS if r not in reqs]
    if bonus:
        lines += ["", "## Bonus (not required)", ""]
        for b in rng.sample(bonus, min(2, len(bonus))):
            lines.append(f"- {b}")
    return "\n".join(lines)


def _render_recipe(rng: random.Random, g: dict) -> str:
    """v2: ingredients in a prose sentence; steps as shuffled narrative."""
    lines = [f"# {g['name']}", ""]
    meta = []
    if g["time_minutes"] is not None:
        meta.append(f"ready in {g['time_minutes']} minutes")
    if g["servings"] is not None:
        meta.append(f"serves {g['servings']}")
    lines.append("This one is " + " and ".join(meta) + "." if meta else "A reader favorite.")
    ings = g["ingredients"]
    if len(ings) > 1:
        prose = "You'll need " + ", ".join(ings[:-1]) + ", and " + ings[-1] + "."
    else:
        prose = "You'll need " + ings[0] + "."
    lines += ["", prose, "", "## Method", ""]
    steps = list(g["steps"])
    rng.shuffle(steps)
    lines.append(" ".join(steps))
    return "\n".join(lines)


def _render_financial(rng: random.Random, g: dict) -> str:
    import datetime
    company = rng.choice(_BRAND)
    d = datetime.date.fromisoformat(g["period_end"])
    human = f"{d.strftime('%B')} {d.day}, {d.year}"
    prior_rev = round(g["revenue"] * rng.uniform(0.75, 1.15), 1)
    prior_ni = round(g["net_income"] * rng.uniform(0.6, 1.2), 1)
    prior_eps = round(g["eps_diluted"] * rng.uniform(0.7, 1.2), 2)
    def m(v: float) -> str:
        return f"{v:,.1f}"
    return "\n".join([
        f"# {company} reports quarterly results", "",
        f"{company} today announced financial results for the quarter ended {human}.", "",
        "## Consolidated statement of operations (in millions, except per-share data)", "",
        "| Metric | Three months ended | Prior-year quarter |",
        "|---|---:|---:|",
        f"| Revenue | ${m(g['revenue'])} | ${m(prior_rev)} |",
        f"| Net income | ${m(g['net_income'])} | ${m(prior_ni)} |",
        f"| Diluted earnings per share | ${g['eps_diluted']:.2f} | ${prior_eps:.2f} |", "",
        f"Period end: {g['period_end']}",
    ])


_RENDERERS = {"product": _render_product, "job": _render_job, "recipe": _render_recipe,
              "financial": _render_financial}


def render_page(record: dict, family: str, rng: random.Random, noise: float = 0.5) -> str:
    """Render gold record as a messy markdown page. Noise adds boilerplate and
    distractor content around (never inside) the factual section."""
    body = _RENDERERS[family](rng, record)
    parts = []
    if rng.random() < noise:
        parts.append(rng.choice(_BOILER[:1] + _BOILER[5:]))
    parts.append(body)
    if rng.random() < noise:
        other = f"{rng.choice(_BRAND)} {rng.choice(_ADJ)} {rng.choice(_NOUN)} {rng.randrange(100, 999)}"
        parts.append(rng.choice(_BOILER).replace("{other}", other))
        parts.append(f"Related item price: {_fmt_money(rng, round(rng.uniform(9, 999), 2), rng.choice(CURRENCIES))}")
    if rng.random() < noise * 0.5:
        parts.append(rng.choice(_BOILER[1:4]))
    return "\n\n".join(parts)


def make_item(seed: int, index: int, family: str | None = None, noise: float = 0.5) -> dict:
    """One deterministic eval item. Same (seed, index) -> identical item."""
    rng = random.Random(f"{seed}:{index}")
    family = family or rng.choice(FAMILIES)
    gold = _MAKERS[family](rng)
    text = render_page(gold, family, rng, noise=noise)
    return {
        "id": f"gen-{seed}-{index:05d}",
        "family": family,
        "source_text": text,
        "gold": gold,
        "meta": {
            "seed": seed, "index": index, "noise": noise,
            "template": f"{family}-v2",
            "domain": f"{family}-{rng.randrange(1000, 9999)}.example.com",
            "origin": "synthetic-generator",
        },
    }


def generate(seed: int, n: int, families: list[str] | None = None, noise: float = 0.5) -> list[dict]:
    fams = families or FAMILIES
    return [make_item(seed, i, fams[i % len(fams)], noise) for i in range(n)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--families", nargs="*", choices=FAMILIES, default=None)
    ap.add_argument("--noise", type=float, default=0.5)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    items = generate(args.seed, args.n, args.families, args.noise)
    with open(args.out, "w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"wrote {len(items)} items -> {args.out}")


if __name__ == "__main__":
    main()
