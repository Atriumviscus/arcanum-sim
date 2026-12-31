# Direction: emergence first, classify in hindsight

Living design doc for the next generation of the sim (started Dec 2026). Not built yet; discussion stage. The older `DESIGN_NOTES.md` covers v1–v3.

Aaron's decision: stop dictating macro rules ("if X then a revolution happens"). Get the micro rules right, let events emerge from individuals' and organizations' actions, and classify what happened afterwards (graph and statistical clustering).

## Open questions (don't forget)
1. **How rich are ordinary people's decisions?** Leaning: every person is a row in the arrays; notable people (mages, rulers, industrialists, officers, anyone the player meets) are full objects with richer decisions.
2. **What stays explicit?** Institutions are real objects that agents act on (see Institutions). Transitions between regimes emerge. Candidate bridge: regimes fall when armed agents defect or refuse orders ("who holds the guns").
3. **Migration path:** keep v3's world (map, genetics, classes); replace the politics layer; log every action; cluster into episodes; classify; write the chronicle from the classifier.
4. **Economics:** first pass written (see Economics); prices, money and credit still open.

## Aaron's framing
- From any starting point there are nominally competent states, each stable, declining or growing. That trajectory nudges most attributes slightly and some strongly (trust, will, loyalty).
- State capacity = the ability (or not) to handle threats: revolutionaries, rogue mages, banditry, anything else.
- Where state power is absent, elite figures should emerge, but only from micro rules, never placed by hand.
- Macro quantities come from aggregating micro: wealth ← skill ← education + institutions + intelligence ← parentage + nutrition.
- Power and history are driven largely by **competing organizations**. Some are elite-run and elite-populated; some depend on large numbers of ordinary people (armies).
- **How things happen:** capital is taken, directed and invested in something by someone (warmaking capability, reservoirs, magic beans). This should drive events.
- People are more or less effective inside organizations, for many reasons; that belongs in the individual.
- Wants millions of people, feasibly.

## Macro targets ("stylized facts") the micro rules should reproduce
Used to validate, not to script. Check across many seeds.
- **Power vacuums fill:** after collapse, a few strongmen consolidate followers and most fail; some become "stationary bandits" (Mancur Olson) who turn into new states.
- **Cohesion decays across generations:** Ibn Khaldun's asabiyyah; dynastic/secular cycles (Turchin).
- **Wealth is heavy-tailed** (cf. Sugarscape).
- **Status persists through surnames for centuries** (Gregory Clark, *The Son Also Rises*). Measurable via houses.
- **City sizes follow Zipf's law.**
- **Malthusian equilibrium before industry, then escape; demographic transition.**
- **Conflict sizes are power-law distributed** (Richardson's law).
- **State reach decays with distance from the capital** (Boulding's loss-of-strength gradient).
- **Homicide falls as states monopolize violence:** European rates fell from tens per 100,000 in the late Middle Ages to ~1 by the 20th century (Manuel Eisner; Norbert Elias's "civilizing process").
- **Flynn effect:** average realized intelligence rises with nutrition and schooling.
- **Organizational ecology:** new organizations die young often ("liability of newness"); the number of organizations of a kind rises, then competition thins them (Hannan & Freeman).
- **Fiscal crises precede revolutions** (France 1789; Skocpol); **unpaid armies mutiny** (e.g., the Spanish Army of Flanders' repeated mutinies over arrears).
- Earlier v3 targets still apply (serfdom ending ~1800–1860 in most histories; repression backfiring; mage rule declining).

## Data-oriented design (how to reach millions)
- **Object style (v3):** each person is a Python object scattered in memory; every rule loops over people one at a time in the interpreter.
- **Data-oriented style:** one numpy array per attribute ("columns", like Power BI's VertiPaq engine). A rule is one statement applied to everyone at once:
  ```python
  poor = income < 0.2
  happiness[poor] -= 0.05
  loyalty[poor]   -= 0.02
  age += 1
  ```
- **Measured** for 1M people, 5 attributes, that rule: Python objects (leanest `__slots__` kind) 61 ms and 176 MB; numpy arrays 3.7 ms and 18 MB. **16× faster, 10× smaller**, and the gap grows with real rules and Mesa's overhead. v3 runs ~8 µs per person-year, i.e. ~8 s per year at 1M.
- ~40–50 attributes at 1–4 bytes each → ~100–200 MB per million people.
- Costs: rules are written as masks ("everyone where X, do Y"), not `if` per person; rich branching decisions belong to notable-people objects; births and deaths need slot recycling.
- Social network for the masses: sparse matrix (scipy.sparse, ~10–20 ties each); contagion = sparse matrix × vector. NetworkX for notables and analysis only.
- Different clocks: monthly for beliefs/unrest, yearly for demography.
- Game-industry name: **ECS (entity-component-system)**, as in Unity DOTS and Bevy.
- CPU first; Numba or Rust later if needed. A GTX 1050 is a weak target for GPU compute.

## The ordinary person
Design rule: **every attribute needs an input and an output** (something changes it, and it changes behavior). Otherwise it's decoration.

| Layer | Contents | Changes |
|---|---|---|
| Inherited at birth | attunement, intelligence potential, temperament baseline, sex, birth date/place, parents | never |
| Personality | **HEXACO** (Honesty-Humility, Emotionality, eXtraversion, Agreeableness, Conscientiousness, Openness) | very slowly |
| Durable state | health, realized intelligence, skills by domain, wealth, religion (category), piety, education | yearly |
| Beliefs | trust in state, grievance, fear, **loyalty slots** (crown, faith, patron, kin, class, each organization they belong to) | monthly |
| Mood | happiness relative to a personal baseline, anger | monthly |
| History | trauma/victimization counters by type (witnessed violence, assault, loss of family, famine, displacement, harmed by a mage); notable events | on event |
| Tastes | a few likes/dislikes (drive friendships via homophily, consumption, migration) | rarely |
| Ties | kin, friends, patron, workmates, org memberships (sparse) | occasionally |
| Opinions | computed on demand from the above + circumstances + friends' views | not stored |

Notes:
- **HEXACO over Myers-Briggs:** MBTI is categorical and unreliable on retest; Big Five / HEXACO are continuous and research-backed. HEXACO's Honesty-Humility predicts exploitation and antisocial behavior (also good for predatory mages).
- **Violence = disposition × situation.** Disposition: low self-control (Gottfredson & Hirschi) ≈ low conscientiousness + low agreeableness + low honesty-humility. Situation: routine activity theory (motivated offender + suitable target + **no capable guardian**, i.e. weak state capacity). Weak states also breed honor cultures and feuds (Nisbett & Cohen). Unprovoked "random" violence exists but only in a tiny extreme tail; situational violence dominates.
- **Trauma counters** follow adverse-childhood-experience research: accumulated adversity → worse health, lower trust, more violence, and a cycle of violence across generations. Also feeds the "stacked stressors" needed for mass action.
- **Happiness adapts** toward a personal baseline (hedonic adaptation); change against expectations moves it, so J-curves emerge.
- **Loyalty is a set of targets, not one number.** Competing loyalties are where coups, schisms and defections come from.
- **Intelligence = potential (inherited) × realization (nutrition, schooling).**
- **Religion category + piety number;** piety buffers unhappiness and raises loyalty to the faith; conversion spreads through ties (Openness raises willingness).

### Effectiveness inside organizations
Add to individuals (mostly derived, some stored):
- **Skills by domain:** martial, administrative, craft/engineering, commerce, scholarly/arcane, religious, agricultural. Grow with practice and teaching.
- **Competence in a role** = relevant skill + realized intelligence + conscientiousness + experience in role.
- **Ambition**, **charisma** (extraversion + reputation), **corruption propensity** (low honesty-humility), **loyalty to the org**, **tenure**.

## Institutions (organizations)
Yes: simulate them as first-class entities. They're few (thousands, not millions), so they can be full objects.

**What an organization has:** type, name, founder and leadership (notable people), members (sparse person × org table with role/rank), treasury and assets, mandate/goals, recruitment and promotion rules, cohesion, reputation/legitimacy, internal factions, relations with other orgs (allied, rival, captured, subordinate).

**Elite vs. mass organizations:**
- *Elite-run, elite-populated:* academies (already exist), noble houses/dynasties, banks and trading companies, cabinets and councils, secret societies, mage conclaves.
- *Elite-run, mass-populated:* armies, churches, state bureaucracies, firms/factories, guilds, unions, revolutionary parties, bandit gangs.
- Mass organizations' power ≈ numbers × cohesion × equipment × leadership quality. Elite organizations' power ≈ capital, information, connections, magic.

**What makes organizations more or less effective (emergent from members):**
- **Principal–agent problem:** leaders want one thing, members another; monitoring is costly. Shirking, corruption, desertion and embezzlement emerge from members' traits and loyalties.
- **Promotion rules:** merit, patronage, seniority or birth. Patronage builds loyalty but lowers competence; merit the reverse. Max Weber's distinction between bureaucratic and patrimonial organization. Different rules make some orgs outcompete others.
- **Leaders matter more than members,** weighted by rank.

**Organizational life cycle:** founding (a notable person with capital, an opportunity and followers), growth, capture (one org takes over another, e.g., state capture), schism (internal factions split; detectable with community detection on the org's internal network), merger, death.

**Armies specifically:** soldiers from the masses, officers from elites, a chain of loyalty. Pay arrears → mutiny. War needs money → taxes and borrowing → the **fiscal-military state** (John Brewer: Britain's ability to tax and borrow won its wars). A state that can't pay can't fight, and a state that defaults can fall.

**Overlapping memberships** (soldier + churchgoer + guild member + client of a patron) feed the loyalty slots and create cross-pressure, which is where defections come from.

## Capital and investment: how things happen
Capital is taken, directed and invested in something by someone. Model **projects** explicitly:
- A project has an owning organization, a manager (a notable person), required inputs (money, labor, materials, magic), time to build, maintenance, output, and risk.
- Examples: factories, mines, canals, reservoirs and irrigation, roads and railways, fortresses, fleets, standing armies, academies and libraries, enchanted artifacts, magical crops ("magic beans").
- Notable agents decide what to invest in from their goals and expected returns; their competence and honesty affect cost overruns, embezzlement and failure.
- Projects drive events: a failed canal bankrupts its bank, a reservoir lets a region outgrow its neighbors, an arsenal makes a war thinkable, an embezzled army fund becomes a scandal.

## Economics (first pass)
Aaron's framing: resource discovery drives it, and the generated resource maps solve many problems. Ease or difficulty of harvesting and transport; cumulative micro risk of banditry, raiding and seizure; investment in yields and exploration; capacity and demand; business cycles and shocks arising from the micro. These should cause spirals and classifiable events. Population growth and expanding trade are future demand, investments are future supply, reversals happen, and failure should feed back into the forces acting on institutions and leaders. Personalities shape the responses.

**Discovery and knowledge**
- Deposits exist in the map but are **unknown until found**. Each organization (and rumor network) has its own knowledge layer.
- Prospecting is a project; geology/arcane knowledge raises the chance of finding things and the accuracy of estimates.
- Estimates are uncertain and can be wrong (overestimated deposits → busts).
- A rich find can set off a **rush**: migration, boom towns, prices spiking locally, banditry where state reach is thin (cf. California 1849).

**Extraction and depletion**
- Easiest deposits get worked first; costs rise as they deplete (diminishing returns). Investment raises yields.

**Transport**
- Cost by terrain; **water transport is far cheaper than overland** before railways, so rivers and coasts matter. Canals, roads and railways are projects that redraw the cost map.
- Expected pattern: **von Thünen rings** (perishable and bulky goods produced near cities, others farther out).

**Risk and protection**
- Banditry, raiding and seizure raise effective transport cost (a risk premium).
- Protection is something organizations sell: escorts, garrisons, or protection rackets. States and bandits compete to sell it (Charles Tilly: state-making as organized crime).

**Markets and prices**
- Markets per settlement or region (hundreds), not per person. Households decide consumption as arrays.
- Prices move with stocks and flows (shortage up, surplus down). No full general equilibrium.
- Agents know only local and network information, with delays. Information lag is a major source of cycles.
- Start with one unit of account; money and credit later.

**Expectations, investment and cycles**
- Investors project demand from what they see (population, trade, prices). Personality shapes the projection: overconfidence, extrapolation, risk appetite, loss aversion.
- **Investment lag → oscillation:** supply arrives years after the decision, so everyone builds in the boom and the glut arrives together (the "cobweb" or hog cycle).
- **Credit amplifies:** stability encourages leverage, leverage makes the system fragile (Hyman Minsky); manias, panics and crashes (Charles Kindleberger).
- **Bank runs are threshold cascades,** the same mechanism as riots.

**Famine**
- Famines can happen with food present: people lose the income or entitlement to buy it (Amartya Sen; Bengal 1943). The micro markets should be able to produce this.

**Failure feeds back**
- Leaders and institutions are judged on performance (blame goes to whoever looks responsible).
- Responses depend on personality: cut losses, double down (sunk cost), or "gamble for resurrection" (losing leaders escalate, as in wars).

**Economic episodes for the classifier:** boom, bust, panic, bank run, bubble, rush, famine, depression, price shock, trade collapse.

**Economic stylized facts to reproduce:** heavy-tailed wealth; **Engels' pause** (output rising while real wages stagnate, Britain ~1790s–1840s); von Thünen rings; cobweb cycles; famines alongside food exports; **price convergence along trade routes** as markets integrate (19th-century grain prices; O'Rourke & Williamson); resource-curse states; test the Kuznets curve.

## Technology and invention (first pass)
Aaron's question: can advancements be generated algorithmically or agentically, rather than scripted ("rifling unlocked in 1822")? Yes.

- **Technologies as combinations** (W. Brian Arthur, *The Nature of Technology*; Martin Weitzman's recombinant growth): every technology is built from existing components and principles. Represent known components, principles, materials and capabilities; inventors try combinations.
- **The "adjacent possible"** (Stuart Kauffman): only combinations of what already exists are reachable, so the frontier grows outward from what's known.
- **Effects are expressed in sim levers, not hand-written:** yield per resource, extraction cost, transport cost by terrain, lethality, range, health, information speed, construction cost, resistance to magic disruption, energy. A new invention is a bundle of changes to levers, computed from its parts' properties. That keeps it mechanically meaningful without authoring each one.
- **Inventors are agents:** chance of a breakthrough ≈ ingenuity × access to knowledge (education, networks, academies, libraries) × resources (a patron or firm funding it) × need.
- **Need pulls invention (induced innovation):** inventors work on what's expensive (Robert Allen: Britain's high wages and cheap coal made steam engines pay first).
- **Diffusion:** spreads through networks, migration, trade, espionage; slowed by secrecy, guild monopolies, patents, mage-rule suppression.
- **Multiple independent discovery** (calculus, evolution, the telephone) should emerge when prerequisites mature in several places. Calibration target.
- **Magic research works the same way:** spells or rituals as combinations of arcane principles, discovered by mages at academies. Includes an arms race: tech that resists magic disruption vs magic that overcomes it.
- **Names and descriptions:** procedural grammar (Tracery) from the components, or an LLM.
- **Agentic (LLM) generation:** possible but best kept to world-gen or flavor, not the hot loop. The algorithm decides the mechanics; the LLM proposes names, descriptions or candidate combinations in a fixed schema that the sim validates. Costly and non-reproducible at runtime; a local model on a GTX 1050 is limited to small ones.

## Hindsight classification
- Log every action as (x, y, time, who, what, organization).
- Group into episodes with density-based clustering (DBSCAN / HDBSCAN, scikit-learn).
- Classify with Aaron's definitions:

| Feature | Riot | Rebellion | Revolution |
|---|---|---|---|
| Duration | days | months | months–years |
| Spread | one district | a region | the realm |
| Elite leaders | none | one leader or claimant | a vanguard of counter-elites |
| Outcome | rulers unchanged | ruler replaced, same system | institutions changed |

- Also cluster episodes unsupervised to find types nobody named.
- Factions: community detection on the social network. Eras: change-point detection (`ruptures`).
