# Direction change: emergence first, classify in hindsight (Dec 2026)

Aaron's decision: stop dictating macro rules ("if X then a revolution happens"). Instead, get the micro rules right, let events emerge from individuals' actions, and classify what happened afterwards (graph and statistical clustering). Not started yet; discussion stage.

## Open questions (don't forget)
1. **At what level do agents decide?** Every individual (vectorized), households/pops for the masses with rich individuals only for notable people, or a mix.
2. **What stays explicit?** Probably institutions (governments, laws, who commands the army) as real objects agents act on; transitions emerge. Candidate bridge: regimes fall when armed agents defect or refuse orders ("who holds the guns").
3. **Migration path:** keep v3's world (map, genetics, classes, governments as institutions); replace the politics layer; log every action; cluster into episodes; classify; write the chronicle from the classifier.

## Aaron's framing
- Start from a general starting point; at any moment there are nominally competent states, each stable, declining or growing. That trajectory nudges most attributes slightly and some strongly (trust, will, loyalty).
- State capacity = the ability (or not) to handle threats: revolutionaries, rogue mages, banditry, anything else.
- Where state power is absent, elite figures should emerge, but only from micro rules, never placed by hand.
- Macro quantities come from aggregating micro: wealth ← skill ← education + institutions + intelligence ← parentage + nutrition.
- Wants millions of people, feasibly.

## Macro targets ("stylized facts") the micro rules should reproduce
Used to validate, not to script. Check across many seeds.
- **Power vacuums fill:** after state collapse, a few strongmen consolidate followers and most fail; some become "stationary bandits" (Mancur Olson) who turn into new states.
- **Cohesion decays across generations:** Ibn Khaldun's asabiyyah; dynastic/secular cycles (Turchin).
- **Wealth is heavy-tailed:** a Pareto-like top tail emerges from multiplicative accumulation (cf. Sugarscape).
- **Status persists through surnames for centuries** (Gregory Clark, *The Son Also Rises*). Measurable here via houses.
- **City sizes follow Zipf's law.**
- **Malthusian equilibrium before industry, then escape; demographic transition** (mortality falls, then fertility).
- **Conflict sizes are power-law distributed** (Richardson's law). Validation for the episode clustering.
- **State reach decays with distance from the capital** (Boulding's loss-of-strength gradient), so banditry and autonomy appear at the edges.
- Earlier v3 targets still apply (serfdom ending ~1800–1860 in most histories; repression backfiring; mage rule declining).

## Micro mechanisms that should produce those
- **Trust/loyalty as beliefs updated by experience:** protected or robbed, taxed fairly or not; spread through social ties.
- **Patron–client attachment:** people attach to whoever offers protection or income; preferential attachment gives a few "big men." In a vacuum they become warlords.
- **State capacity built from agents:** tax compliance, officials' and soldiers' loyalty, reach by distance.
- **Mobilization as threshold cascades on the social network** (Granovetter).

## Hindsight classification
- Log every action as (x, y, time, who, what).
- Group into episodes with density-based clustering (DBSCAN / HDBSCAN, scikit-learn).
- Classify with Aaron's definitions (riot / rebellion / revolution: duration, spread, elite share, outcome) and also cluster episodes unsupervised to find unnamed types.
- Detect factions with community detection on the social network; find eras with change-point detection (`ruptures`).

## Scaling to millions
- Data-oriented design: one numpy array per attribute (struct of arrays), not one Python object per person. Vectorized updates over 1M agents take milliseconds per operation.
- Rich Python objects only for notable people (mages, rulers, elites, anyone the player meets).
- Social network for the masses as a sparse matrix (scipy.sparse, ~10–20 ties each); contagion = sparse matrix × vector. NetworkX for notables and for analysis, not for millions.
- Different clocks: monthly for unrest, yearly for demography.
- Later if needed: Numba, Rust. A GTX 1050 is a weak target for GPU compute; CPU vectorization first.
