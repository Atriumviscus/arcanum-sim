# Arcanum Sim: Design Notes

Living notes for the magick-vs-technology agent simulation (Mesa). Code: `arcanum_sim.py` (v1), `arcanum_v2.py` (v2), `arcanum_v3.py` (v3, Dec 2026).

**Working agreement:** Claude keeps the realism mechanics it adds and keeps adding them when it sees an opportunity.

## Decisions so far
- **Magic destabilizes technology**, not the reverse.
- **Attunement is innate, heritable and rare**, like genius. Top ~1% are mages; the next ~1.7% are **minor talents** who take trades (healers, battlemages, more later).
- **Ley sites = amplifiers + academies.** Mages pursue personal power like the worst kind of academic: apprentices and research assistants serve the masters, and the chair of each academy grows stronger with every apprentice. Mages generally don't need resources; ley is not an economic input.
- **Technologists are engineers/inventors/industrialists**: ingenuity (heritable ~0.5) × opportunity (schooling, technologist parents, nearby industry; serfdom blocks most of it). Common people benefit from tech by working in factories.
- **Government type determines the role of common people** (serfs, peasants, workers).
- **Class struggle parallel:** aristocracy (mages) vs rising middle class (technologists) vs lower classes. Labor movement / socialism is a faction that challenges councils politically and violently.
- **Government types:** traditional monarchy (non-mage rulers), mage-ruled, council, commune. More later (conclave of mage houses, constitutional monarchy).
- Mages are morally varied and need non-mages far less than technologists, capitalists and governments do.
- **Mechanics added by Claude and kept:** reform from above (monarchy abolishes serfdom when a rival out-industrializes it); repression backfires (each massacre adds permanent grievance; just monarchs pass Factory Acts instead).

## v1 and v2 (summary)
- v1: one aptitude axis, conformity, factories, smog, ley sites. Lesson: runaway loops; rules built on averages break at high density.
- v2: genetics, demography, magic breaks machines, two realms, tolerance → zoning → expulsion, coups, revolutions, usurpation.
- v2 findings: sharp tipping point in mage-rule tech suppression (0.25 never revolts, 0.4 nearly always); ley-count differences in single runs were chance (judge changes across 10+ seeds).

## v3 (what exists)
- **World:** 60×40 continent from simplex noise (sea, plains, hills, mountains, fertility, iron, coal). 5 realms carved as noisy Voronoi regions. 5 academies at ley sites.
- **People:** attunement (mages: apprentice 15–29, master 30+; minor talents: healer or battlemage at 18) and ingenuity (technologist at 18 if ingenuity + opportunity ≥ threshold; else peasant/serf; peasants become workers where factories hire).
- **Mage power** = innate × (1 + study/20) + 0.15 per apprentice if chair of an academy. Healers lower nearby death rates; battlemages and court mages strengthen the state; independent masters form the mage faction.
- **Factories** founded by technologists (communes: state planning by workers), helped by nearby iron/coal, staffed by workers, run better with engineers nearby, broken down by magic.
- **Governments (data table GOVERNMENTS):** schooling, factory rule, mage stance, serfdom, exploitation.
  - Monarchy: royal house, heirs, dynasties dying out; abolishes serfdom when the middle classes grow *or* from above; bourgeois revolution → council; just kings pass Factory Acts, others fire on strikers.
  - Mage-ruled: archmage with incumbency/usurpation; predatory archmages provoke peasant revolts that crown a non-mage house; townsfolk revolutions → council; brain drain of technologists.
  - Council: escalates against mages; Factory Acts under union pressure; vulnerable to uprisings and mage coups.
  - Commune: state factories, universal schooling, expels mages but keeps minor talents; reaction back to council when the movement fades.
- **Labor movement:** grievance = exploitation + smog + crowding − regulation + martyrs. Strikes halve output; uprising when organized workers outweigh the state.

### Findings from v3 tuning (10 seeds)
- Serfdom abolished from above in every history; median year 1819, earliest 1784.
- Workers' uprisings in 5 of 10 histories, mostly where realms repressed instead of reforming; reaction restores councils in 2.
- Peasant revolts against predatory archmages in 9 of 10; mage coups in 2 of 10.
- Showcase seed 5: Talvaren swings commune ↔ council three times; Helmark commune 1937–1979; mages seize Helost in 1942.

## Scale and performance
- ~8 µs per person-year in plain Python. Real-time play with a slow game clock leaves a big budget per tick.
- What actually costs: interactions (everyone considering everyone: relationships, rumors, pathfinding), world-gen pre-history, and multi-seed tuning runs.
- Plan for millions: named individuals for notable people (mages, rulers, technologists, anyone the player meets) + "pops" (groups by place/class/trade, like Victoria 3) for the masses; full detail near the player, statistical abstraction far away.
- The real limits are legibility (a mechanic the player can't perceive doesn't exist) and balancing interactions between mechanics.

## Unrest: riots, rebellions, revolutions (to build)
- **Riot:** a mass outpouring of violent rage. Local, short, no leaders. Trigger: an acute shock (bread price spike, massacre, wizard atrocity) on top of grievance. Property destroyed, deaths, repression. Rulers stay.
- **Rebellion:** rejects the ruling authority, not the system. Needs a leader and sustained grievance vs state capacity. Outcome: a new ruler or house, same kind of government. (v3's peasant revolt is close to this.)
- **Revolution:** rejects the system. Led by a vanguard of other elites. Needs counter-elites + mass mobilization + a weakened state.
- **Theory to borrow:** Granovetter threshold cascades (riots); Kuran preference falsification (sudden collapse); Olson collective action (why the threshold is high); James C. Scott moral economy (subsistence threats); Davies J-curve / Tocqueville (rising expectations then a drop); Skocpol (state breakdown from war or fiscal crisis); Turchin elite overproduction (surplus technologists as the vanguard).
- **High threshold for mass action:** require stacked stressors (malevolent wizards, unbearable work, famine, war, crime and victimization).

## Economy and inequality (to build)
- Households earn by role: rents, wages, profits, subsistence.
- Prices from supply and demand; trade between realms.
- Real wages and a Gini coefficient per realm. Reproduce **Engels' pause** (output up, real wages flat, Britain ~1790s–1840s) and test the **Kuznets curve**.
- Feeds unrest: price spikes → riots; visible inequality → grievance; subsistence crises → peasant rebellion.

## Gameplay (open question)
- Observer / legends mode; grand strategy (play a realm's government); dynasty (play a mage or royal house); Mount & Blade (one character in the living world); roguelike; isometric RPG.
- Cheapest first prototype: a text turn loop where the sim pauses each decade for the player's realm.

## Interface (to build)
- Streamlit dashboard: settings sliders, run button, year slider for the map, charts, searchable chronicle, realm tables; later NetworkX court and family graphs.
- Later: per-year JSON snapshots for a web front end.

## Ideas still open
- Coalitions: workers + benevolent mages vs factory owners; mages + industrialists vs workers ("marriage of iron and rye").
- Characters: head of state plus advisors with traits and opinions; policy from weighted advisor votes; random events as data tables.
- Magical beasts (ley wilderness habitat) and enchanted items (magic's form of capital).
- **Warfare:** Lanchester's laws; mages as area power that makes guns misfire nearby; attrition favors tech, decisive battles favor mages.

## Planned reference tables (CSV)
- **Causes of war, 1700–1919:** cause, category, preconditions the sim can measure, typical belligerents, example wars, typical outcome.
- **Raw resources of the period:** resource, terrain, extraction tech, inputs/outputs, uses, era of importance.

## Build order
1. ~~v2~~ done.
2. ~~v3: map + classes + governments + labor~~ done.
3. **Interface (Streamlit).**
4. **v4: characters and events (NetworkX)** + riot / rebellion / revolution split.
5. **v5: economy and inequality.**
6. **v6: war.**
7. **Chronicles → Tracery.**

Rule of thumb: stay in a library until the model asks a question it can't answer.
