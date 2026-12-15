# Lokálny RAG — Company Server Ontology

Lokálna webová RAG (Retrieval-Augmented Generation) aplikácia v Pythone 3.11+ a Streamlite. Odpovedá na otázky o existujúcej ontológii firemných serverov `company_server.owl` a o desiatich PDF dokumentoch v `PDFs/`. Všetko beží lokálne v Dockeri cez Ollama; aplikácia nepoužíva cloudové služby ani platené API.

> **Dôležité:** RAG aplikácia nie je plnohodnotný OWL DL reasoner. Pracuje s explicitnými tvrdeniami ontológie a s bezpečne odvodenými faktami (inverzné vlastnosti, symetria `connectedTo`, hierarchia tried, pamäťové intervaly z `equivalentClass`). Nevykonáva úplné tableau dokazovanie, kontrolu konzistencie ani tranzitívny uzáver `dependsOn`.

## Obsah

- [Účel aplikácie](#účel-aplikácie)
- [Rýchly štart](#rýchly-štart)
- [Modely](#modely)
- [Architektúra RAG](#architektúra-rag)
- [Spracovanie PDF](#spracovanie-pdf)
- [Spracovanie OWL ontológie](#spracovanie-owl-ontológie)
- [História a SQLite](#história-a-sqlite)
- [Docker Compose](#docker-compose)
- [Používanie webovej aplikácie](#používanie-webovej-aplikácie)
- [Benchmark](#benchmark)
- [Testovací skript](#testovací-skript)
- [Testovacie otázky](#testovacie-otázky)
- [Hardvér a obmedzenia](#hardvér-a-obmedzenia)
- [Konfigurácia](#konfigurácia)
- [Troubleshooting](#troubleshooting)
- [Štruktúra projektu](#štruktúra-projektu)

## Účel aplikácie

Používateľ napíše otázku v slovenčine alebo angličtine. Aplikácia:

1. Nájde relevantné úryvky z PDF a textové záznamy vytvorené z OWL.
2. Doplní ich o históriu konverzácie a o štruktúrované fakty z ontológie.
3. Pošle prompt vybranému lokálnemu modelu cez Ollama.
4. Zobrazí odpoveď, použité zdroje, čísla PDF strán, úryvky a benchmark.
5. Uloží konverzáciu, zdroje a meranie do SQLite.
6. Umožní porovnať modely a exportovať výsledky do CSV/JSON.

Aplikácia podporuje aj nadväzné otázky typu „Kto ho spravuje?“, „Akú má pamäťovú kategóriu?“, „Kde sa nachádza?“, „Ktoré služby hostuje?“. Pri rozlíšení zámena používa históriu: najprv jednoznačnú entitu z poslednej používateľskej otázky, inak server z poslednej odpovede.

## Rýchly štart

Predpoklady: Docker s Docker Compose v2, Linux, aspoň približne 16 GB voľnej RAM (odporúčané 32 GB), voľné porty `8501` a `11434`.

```bash
docker compose up -d
```

Po prvom spustení stiahnite modely do Ollama volume:

```bash
docker compose exec ollama ollama pull bge-m3
docker compose exec ollama ollama pull qwen3:4b
docker compose exec ollama ollama pull gemma3:4b
docker compose exec ollama ollama pull llama3.1:8b-instruct-q4_K_M
```

Potom otvorte:

```text
http://localhost:8501
```

Pri prvom otvorení aplikácia automaticky vytvorí vektorový index z 10 PDF a OWL (pokiaľ je `bge-m3` dostupný). Trvá to podľa CPU a disku pár minút. Index sa uloží do volume `rag_index`; pri nezmenených PDF/OWL sa už neindexuje znova.

Zastavenie:

```bash
docker compose down
```

**Pozor:** `docker compose down -v` zmaže aj volume `ollama_data`, `rag_index` a `chat_db`, teda stiahnuté modely, index a históriu konverzácií.

## Modely

Embeddingový model je pre všetky porovnania rovnaký:

- `bge-m3` — embeddingy úryvkov aj otázok.

Generatívne modely:

- `qwen3:4b` — predvolený model, vhodný na CPU.
- `gemma3:4b` — 4B model, vhodný na CPU.
- `llama3.1:8b-instruct-q4_K_M` — 8B model, spustiteľný na CPU, ale pomalší a pamäťovo náročnejší.

Všetky tri modely dostávajú rovnaký embedding, rovnaký počet vyhľadaných úryvkov, rovnaké kontextové okno a rovnaké systémové pravidlá. Tag `qwen3:4b` je v Ollama „thinking“ variant; aplikácia nechá model dokončiť uvažovanie oddelene a zobrazí iba finálnu odpoveď. Ak Qwen3 vyčerpá výstupný limit počas uvažovania, aplikácia automaticky požiada o krátku finálnu odpoveď (prefilled marker „Krátka odpoveď:“); merania oboch volaní sa spočítajú. Tento model preto môže byť pri zložitejších otázkach výrazne pomalší než Gemma3 4B. Modely sa nespúšťajú súčasne:

- pri prepnutí modelu aplikácia najprv uvoľní predchádzajúci generatívny model cez Ollama `keep_alive=0`,
- až potom načíta nový model,
- pred každou generáciou ešte overí, že v pamäti nie je iný generatívny model.

Embeddingový model `bge-m3` sa môže nachádzať v pamäti súčasne; nie je to generatívny model.

### Hardvérové poznámky

Cieľový notebook: AMD Ryzen 7 8845HS, 32 GB RAM, integrovaná AMD Radeon 780M, Linux (Zorin OS).

- 4B modely by mali bežať pohodlne; `qwen3:4b` je však „thinking“ variant a pri zložitejších otázkach môže stráviť desiatky sekúnd uvažovaním. Gemma3 4B je v našich meraniach výrazne rýchlejšia.
- 8B model je spustiteľný, ale môže byť výrazne pomalší a náročnejší na RAM.
- Kontextové okno zvyšuje spotrebu pamäte. Predvolená hodnota je `4096` tokenov; pre 8B model neodporúčame predvolene väčšie okno.
- Integrovaná GPU zdieľa systémovú RAM, takže „GPU“ automaticky neznamená viac dostupnej pamäte.
- GPU akcelerácia je voliteľná optimalizácia; aplikácia funguje aj v CPU-only režime. Docker Compose je pripravený bez GPU konfigurácie.
- Modely testujte postupne, nie súčasne. Pri `--runs 3` a všetkých 10 otázkach môže plný benchmark trvať desiatky minút.

## Architektúra RAG

```text
PDFs/*.pdf ──pypdf──> text po stranách ──chunk 800/150──┐
company_server.owl ──rdflib──> čitateľné záznamy ──chunk 1200/150──┤
                                                       ▼
                                      embeddingy bge-m3 (Ollama)
                                                       ▼
                                   SQLite + numpy vektorový index
                                                       ▼
otázka ──embedding──> top K úryvkov + fokus entity z histórie
                                                       ▼
                     štruktúrované fakty z OWL (inverzie, kategórie)
                                                       ▼
             systémové pravidlá + história + úryvky + otázka
                                                       ▼
                   vybraný generatívny model cez Ollama /api/chat
                                                       ▼
          odpoveď + zdroje + benchmark + SQLite perzistencia
```

### Vyhľadávanie

- Všetky úryvky sú normalizované embeddingy `float32`.
- Podobnosť je kosínusová (skalárny súčin normalizovaných vektorov).
- Predvolene sa vyhľadá 6 úryvkov (`4`, `6` alebo `8` podľa UI).
- Kandidátov mierne rozšíri diverzifikačný krok, aby sa neopakovali tri časti toho istého dlhého súhrnu.
- Ak sa nájde entita z histórie alebo konkrétny súhrnný záznam, aplikácia ho doplní medzi zdroje (kontextová injekcia). Takýto zdroj má v UI skóre „—“ a je označený ako kontextová injekcia.
- Ak index neobsahuje žiadny relevantný úryvok, aplikácia odpoveď nevygeneruje a používateľa informuje.

### Prompt

Prompt obsahuje:

1. systémové pravidlá (odpovedať iba z kontextu, v slovenčine, odlišovať explicitné a odvodené),
2. históriu konverzácie (posledných 8 správ, orezanú podľa kontextu),
3. štruktúrované fakty z OWL relevantné k otázke,
4. úryvky s označením `[S1]`, `[S2]`, …,
5. aktuálnu otázku.

Do histórie sa nikdy nevkladá celé PDF ani celá ontológia. História obsahuje iba predchádzajúce otázky a odpovede. Aktuálny RAG kontext sa pridáva oddelene.

### Nadväzné otázky

Funkcia `find_focus_entity` v `app/rag/retrieval.py`:

- rozpozná zámená a elipsy (`ho`, `jeho`, `tento server`, `its`, `it`, …),
- ak posledná používateľská otázka obsahuje práve jeden server, použije ho,
- inak použije server z poslednej odpovede,
- doplní vyhľadávací dotaz o fakty fokusovanej entity,
- v prompte označí, na ktorú entitu sa otázka nadväzuje,
- vždy doplní záznam fokusovanej entity medzi zdroje.

## Spracovanie PDF

Súbory v `PDFs/` sa nemenia. `pypdf` extrahuje text po stranách; poškodený PDF sa preskočí s varovaním, ktoré sa zobrazí v UI a v indexačnom výsledku.

- Chunk: približne `800` znakov.
- Prekrytie: `150` znakov.
- Hranice sa snažia padať na koniec vety alebo slova.
- Pri každom chunku sa zachová:
  - názov PDF súboru,
  - číslo strany (1-based),
  - text úryvku.
- Embedding sa vytvorí cez `bge-m3`.
- Index sa ukladá do `rag_index/rag_index.sqlite3` (Docker volume `rag_index`).

Index má fingerprint z obsahu PDF, OWL, embedding modelu a chunkovacích parametrov. Pri nezmenených vstupoch sa pri reštarte znova neextrahuje. Tlačidlo **Opätovná indexácia** vynúti nové spracovanie. Starý index sa pri zlyhaní embeddingov nezmaže — nový sa zapíše až po úspešnom vytvorení všetkých embeddingov.

## Spracovanie OWL ontológie

`rdflib` načíta `company_server.owl` (RDF/XML). Neplatný OWL vyhodí chybu a indexácia sa nevykoná. Ontológia sa neupravuje.

Vytvárajú sa čitateľné záznamy týchto typov:

- `instancia` — profily serverov, oddelení a služieb; explicitné vzťahy, dátové hodnoty, inverzné odvodenia, pamäťová kategória,
- `trieda` — hierarchia, priame obmedzenia, ekvivalentné definície, disjunktnosť,
- `vlastnost` — doména, rozsah, inverzia, symetria, tranzitivita (alebo jej absencia), príklady,
- `obmedzenie` — jednotlivé `owl:Restriction` uzly,
- `definicia` — pamäťové intervaly, disjunktné skupiny, súhrny lokalít, správcov, služieb, zálohovania, vlastností a rozsahu ontológie.

OWL záznamy sa delia na približne `1200` znakov s prekrytím `150` znakov (`ONTOLOGY_CHUNK_SIZE`, `ONTOLOGY_CHUNK_OVERLAP`); PDF chunk má `800/150`.

Každý záznam má:

- `source_name = company_server.owl`,
- `entity_id` (lokálny identifikátor entity alebo súhrnu),
- `record_type`,
- pôvodné IRI alebo identifikátor (`iri`),
- čitateľný text.

Príklad záznamu pre `rack01`:

```text
Zdroj: company_server.owl
Typ záznamu: inštancia
Entita: rack01
IRI: https://example.org/company-server#rack01

rack01 je inštancia triedy RackServer.
Nadtriedy: PhysicalServer, Server.
Explicitné vzťahy:
- Je spravovaný oddelením it_department.
- Hostuje službu company_web.
...
Odvodené tvrdenia (z deklarovaných inverzií a symetrie):
- it_department manages rack01.
- company_web hostedOn rack01.
- management01 connectedTo rack01 (zo symetrie).
Odvodená pamäťová trieda: SmallMemoryServer (...).
```

Aplikácia nevymýšľa fakty, ktoré nie sú v OWL alebo bezpečne odvoditeľné z explicitných tvrdení. Súhrnné záznamy (napr. najvyššia `memoryGB`) sa počítajú z aktuálneho OWL pri indexácii, nie sú ručne prepísané z PDF.

## História a SQLite

SQLite databáza je v `data/rag_chat.db` (Docker volume `chat_db`). Obsahuje tabuľky:

- `conversations` — konverzácie, názov, model,
- `messages` — roly `user`/`assistant`, obsah, model, čas,
- `retrieved_chunks` — zdroje použité pri odpovedi (PDF/OWL, strana, entita, text, skóre, typ záznamu, IRI),
- `benchmark_results` — merania.

Implementované operácie:

- vytvorenie novej konverzácie,
- uloženie správy používateľa a odpovede modelu,
- načítanie histórie (posledných 8 správ, voliteľne bez aktuálnej otázky),
- uloženie a načítanie použitých úryvkov,
- výber aktívnej konverzácie a zobrazenie histórie,
- uloženie benchmarku,
- filtrovanie a export benchmarkov.

### Schéma `benchmark_results`

Použitá je požadovaná schéma a navyše jeden stĺpec `llm_time_seconds`, pretože zadanie vyžaduje merať aj vlastný čas volania Ollama. Všetky pôvodne požadované stĺpce sú prítomné:

```sql
CREATE TABLE benchmark_results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id INTEGER NOT NULL,
    message_id INTEGER NOT NULL,
    model TEXT NOT NULL,
    context_tokens INTEGER NOT NULL,
    retrieved_chunks INTEGER NOT NULL,
    retrieval_time_seconds REAL NOT NULL,
    llm_time_seconds REAL,
    load_duration_seconds REAL,
    prompt_eval_duration_seconds REAL,
    eval_duration_seconds REAL,
    total_duration_seconds REAL NOT NULL,
    total_app_time_seconds REAL NOT NULL,
    prompt_eval_count INTEGER,
    eval_count INTEGER,
    tokens_per_second REAL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (conversation_id) REFERENCES conversations(id),
    FOREIGN KEY (message_id) REFERENCES messages(id)
);
```

Časy z Ollama (`total_duration`, `load_duration`, `prompt_eval_duration`, `eval_duration`) sú nanosekundy prevedené na sekundy s presnosťou na tri desatinné miesta. Rýchlosť je `eval_count / (eval_duration / 1_000_000_000)`; ak je `eval_duration` nulová alebo chýba, rýchlosť sa neuloží a v UI sa nezobrazí.

Pri modeli `qwen3:4b` (thinking variant) zahŕňa `eval_count` a `eval_duration` aj tokeny uvažovania, hoci UI zobrazí iba finálnu odpoveď. Rýchlosť a počet výstupných tokenov sú preto pri Qwen3 vyššie než počet viditeľných slov odpovede. Ak sa použije núdzové krátke dovolanie, merania oboch volaní sa spočítajú.

Vlastné časy sa merajú cez `time.perf_counter()`:

- `retrieval_time_seconds` — embedding otázky + vyhľadanie + fokus entity,
- `llm_time_seconds` — HTTP volanie `/api/chat` a prijatie odpovede,
- `total_app_time_seconds` — od spracovania otázky po uloženie odpovede a benchmarku (pred prekreslením UI).

## Docker Compose

Služby:

1. `ollama` — `ollama/ollama`, port `11434:11434`, volume `ollama_data:/root/.ollama`, healthcheck.
2. `rag-app` — build z `Dockerfile`, port `8501:8501`, závisí od zdravého `ollama`, premenné prostredia, read-only mount PDF a OWL, volume `rag_index` a `chat_db`.

Mounty:

```text
./PDFs                  -> /app/PDFs:ro
./company_server.owl    -> /app/company_server.owl:ro
rag_index               -> /app/vector_store
chat_db                 -> /app/data
```

Modely sa v Dockerfile nesťahujú. Patria do volume `ollama_data` a sťahujú sa príkazmi `docker compose exec ollama ollama pull ...` po spustení Ollamy.

`Dockerfile` používa `python:3.11-slim`, nainštaluje `requirements.txt`, skopíruje `app/`, `test_rag.py` a `benchmark_rag.py`, vytvorí `/app/data` a `/app/vector_store` a spustí:

```bash
streamlit run app/app.py --server.port=8501 --server.address=0.0.0.0 --server.headless=true --browser.gatherUsageStats=false
```

PDF a OWL sa do image nekopírujú; pripája ich Compose read-only.

## Používanie webovej aplikácie

V bočnom paneli:

- **Generatívny model** — Qwen3 4B, Gemma3 4B, Llama 3.1 8B Instruct. Prepnutie môže chvíľu trvať; aplikácia uvoľní predchádzajúci model a načíta nový.
- **Kontextové okno** — 2048, 4096 alebo 8192 tokenov; predvolene 4096.
- **Počet vyhľadaných úryvkov** — 4, 6 alebo 8; predvolene 6.
- **Nová konverzácia**, výber existujúcej konverzácie.
- **Index** — informácia, či sa používa existujúci index alebo sa indexuje prvýkrát, počet úryvkov, embedding model, čas vytvorenia, varovania.
- **Opätovná indexácia** — vynúti nové spracovanie PDF a OWL.
- **Stav Ollama a modelov** — chýbajúce modely zobrazia presný `docker compose exec ollama ollama pull <model>` príkaz.
- **Skontrolovať pripojenie znova** — obnoví cache stavu Ollamy (napr. po stiahnutí modelu).

V hlavnej časti:

- **Chat** — história, odpovede, zdroje a benchmark.
- **Porovnanie modelov** — filtre podľa modelu, kontextu a počtu úryvkov; súhrn s priemerom a mediánom; jednotlivé merania; export CSV/JSON.

Sekcia **Použité zdroje** zobrazuje pre každý zdroj názov PDF alebo `company_server.owl`, stranu, krátky úryvok a možnosť zobraziť celý úryvok. Pri ontologickom zdroji je uvedená entita a typ záznamu.

Sekcia **Benchmark** pod odpoveďou zobrazuje:

```text
Celkový čas: 12.345 s
Čas načítania modelu: 2.100 s
Čas spracovania promptu: 1.250 s
Čas generovania odpovede: 8.900 s
Čas vyhľadávania: 0.095 s
Čas volania Ollama: 12.400 s
Celkový čas aplikácie: 12.512 s
Vstupné tokeny: 3120
Výstupné tokeny: 245
Rýchlosť generovania: 27.53 tokenov/s
```

Ak Ollama niektorú časovú hodnotu nevráti, UI zobrazí `—`; rýchlosť sa v takom prípade nevykazuje.

## Benchmark

### Manuálne porovnanie

Pre porovnateľné výsledky:

1. Používajte rovnaký embedding `bge-m3`.
2. Zvoľte rovnaký počet úryvkov pre všetky modely (napr. 6).
3. Zvoľte rovnaké kontextové okno (napr. 4096).
4. Pýtajte sa rovnakú sadu otázok.
5. Pri multi-turn teste použite rovnakú históriu.
6. Pred meraním modelu položte jednu zahrievaciu otázku, ktorá sa nemá započítať do benchmarku.
7. Každú testovaciu otázku spustite aspoň trikrát.

Testovací skript vyššie uvedené automatizuje. UI zároveň jasne označuje nastavenia pri každom meraní a tabuľka porovnania zoskupuje výsledky podľa modelu, kontextu a počtu úryvkov. Nemiešajte teda rôzne nastavenia bez označenia.

### Súhrn v UI

Pre každú skupinu (model + kontext + úryvky) sa zobrazí:

- počet meraní,
- počet jedinečných testovaných otázok,
- priemerný celkový čas,
- medián celkového času,
- priemerný čas generovania,
- medián času generovania,
- priemerná a mediánová rýchlosť generovania,
- priemerný počet vstupných a výstupných tokenov.

### Export

Tlačidlá **Export benchmarku do CSV** a **Export benchmarku do JSON** exportujú všetky polia tabuľky `benchmark_results` a navyše:

- `question` — text používateľskej otázky,
- `answer` — odpoveď modelu.

Export rešpektuje aktuálne filtre v záložke Porovnanie modelov.

## Testovací skript

Skript `test_rag.py` overí:

- načítanie všetkých 10 PDF a neprázdny text,
- korektné preskočenie poškodeného PDF s varovaním,
- načítanie OWL a počty 36 tried, 10 objektových vlastností, 2 dátových vlastností, 20 inštancií, 77 obmedzení,
- neplatný OWL,
- vytvorenie embeddingov `bge-m3` a normalizáciu,
- vytvorenie indexu, opakované použitie bez zmeny vstupov, vyhľadanie `blade01`,
- multi-turn rozlíšenie „Kto ho spravuje?“ → `blade01`,
- rozpočet promptu pre 2048/4096/8192 tokenov,
- SQLite konverzáciu, históriu, zdroje, benchmark, export CSV/JSON,
- odpovede na kontrolné otázky pre každý model.

Predvolene spustí **5 otázok × 3 behy × 3 modely** (45 generovaní) a jednu zahrievaciu otázku pre každý model. Zahrievacie otázky sa do benchmarku neukladajú.

Uložený `test_rag.db` v tomto projekte obsahuje 30 meraní, teda 10 otázok × 1 beh × 3 modely. Predvolený 5×3 režim je správanie skriptu, nie dôkaz plného 3-behového fair testu.

V Dockeri:

```bash
docker compose exec rag-app python test_rag.py
```

Rýchly dymový test (5 otázok, 1 beh, nie je fair benchmark):

```bash
docker compose exec rag-app python test_rag.py --quick
```

Plný fair benchmark so všetkými 10 otázkami a 3 behmi:

```bash
docker compose exec rag-app python test_rag.py --all-questions --runs 3
```

Test bez generovania (PDF, OWL, embeddingy, index, SQLite):

```bash
docker compose exec rag-app python test_rag.py --skip-llm
```

Test jedného modelu:

```bash
docker compose exec rag-app python test_rag.py --models qwen3:4b --all-questions --runs 3
```

Testovacie artefakty sa predvolene ukladajú do `/app/data` v kontajneri (`test_rag.db`, `test_vector_store`, `benchmark_export_test.csv/json`). Produkčný index a produkčnú chat DB neprepisujú. Pri spustení mimo Dockeru skript použije lokálne cesty, ak `/app` neexistuje.

V záložke **Porovnanie modelov** je možné zaškrtnúť **Zahrnúť merania z test_rag.py**, čím sa do tabuliek a exportu pridajú aj benchmarky z `/app/data/test_rag.db`. Produkčná história konverzácií zostane nezmenená; stĺpec `DB` v jednotlivých meraniach rozlišuje `app` a `test`.

Výstupný kód je `0` iba vtedy, keď prejdú všetky kontroly a každý testovaný model správne odpovie aspoň na požadovaný počet otázok. Chýbajúci model zobrazí pull príkaz a test zlyhá.

## Benchmark 135 RAG požiadaviek

Samostatný skript `benchmark_rag.py` meria existujúcu RAG aplikáciu cez 3 modely × 5 otázok × 3 kontexty × 3 počty úryvkov = 135 logických požiadaviek. Naviac vykoná 27 modelových warm-up požiadaviek, ktoré sa do metrík nepočítajú.

Odporúčané spustenie v Dockeri (výstupy zostanú vlastnené používateľom hostiteľa):

```bash
docker compose run --rm \
  --user "$(id -u):$(id -g)" \
  -e HOME=/tmp -e MPLCONFIGDIR=/tmp/mplconfig \
  -v "$PWD:/work" -w /work \
  rag-app python benchmark_rag.py
```

Skript:

- použije existujúci ingestion, retrieval, prompt packing, Ollama klient a `bge-m3`,
- vytvorí nový benchmarkový vektorový index v `benchmark_results/run_*/vector_store` (produkčný `rag_index` a `chat_db` nemení),
- použije fixný primárny výstupný limit 512 tokenov, teplotu 0,1 a seed 42,
- overí 10 PDF a OWL, dostupnosť všetkých troch modelov a `/api/ps`,
- zapíše CSV, `answers.txt`, `summary.md`, `run_config.json`, `warmups.csv` a 6 PNG grafov,
- zaznamená aj prípadné context/output-limit prekročenia a chyby; výsledok sa nepovažuje za striktne validný, ak takéto varovania vzniknú,
- deteguje iGPU alokáciu iba čítaním sysfs a nikdy nemení BIOS, ovládače ani Docker konfiguráciu.

Ak v repozitári existujú požadované cesty `./data/pdfs/` a `./data/ontology/knowledge_base.owl`, skript ich použije prednostne. V tomto projekte používa existujúce `./PDFs/` a `./company_server.owl`; použitá cesta je zapísaná v `run_config.json`.

Po manuálnej zmene iGPU alokácie (napr. 4, 6 alebo 8 GB) stačí skript spustiť znova; vznikne nový timestampovaný adresár.

## Testovacie otázky

Očakávané fakty vychádzajú z `PDFs/10_kontrola_a_otazky.pdf` a z OWL. Skript nekopfíruje odpovede naslepo; kontroluje kľúčové entity/hodnoty v odpovedi modelu.

| # | Otázka | Očakávaný fakt |
|---|--------|----------------|
| 1 | Ktorý server má najvyššiu explicitnú hodnotu memoryGB? | `compute01` = 512 GB; `ExtremeMemoryServer` |
| 2 | Ktoré servery sú vo VirtualCluster? | `production_vm01`, `test_vm01`, `development_vm01` |
| 3 | Ktorý server je explicitne v BranchOffice? | `edge01` |
| 4 | Kto spravuje blade01? | `finance_department`; inverzne `manages` |
| 5 | Ktorý server hostuje poštu a autentifikáciu? | `management01` hostuje `company_mail` a `company_authentication` |
| 6 | Ktorý server používajú ostatné servery na zálohovanie? | `storage01`; 9 explicitných `usesBackupServer` |
| 7 | Akú kategóriu má server s 8 GB? | `SmallMemoryServer`, nie `TinyMemoryServer` |
| 8 | Je možné odvodiť management01 connectedTo rack01? | Áno, zo symetrie `connectedTo` |
| 9 | Je dependsOn automaticky tranzitívna? | Nie; tranzitivita nie je deklarovaná |
| 10 | Je možné zaradiť ten istý server do PhysicalServer aj VirtualServer? | Nie; triedy sú disjunktné |

Príklady nadväzných otázok po odpovedi o `blade01`:

- Kto ho spravuje? → `finance_department`
- Akú má pamäťovú kategóriu? → `VeryLargeMemoryServer` (64 GB)
- Kde sa nachádza? → `MainDataCenter`
- Ktoré služby hostuje? → `company_database`

## Hardvér a obmedzenia

- **RAG nie je OWL DL reasoner.** Aplikácia nerobí úplné odvodzovanie, neoveruje konzistenciu celej ontológie a nevypočítava tranzitívny uzáver `dependsOn`. Odvodzuje iba to, čo je explicitne deklarované alebo bezpečne odvoditeľné (inverzie, symetria `connectedTo`, hierarchia tried, pamäťové intervaly).
- Ontológia má otvorený svet. Chýbajúci údaj neznamená „nie“; znamená „nie je explicitne uvedený“.
- Odpovede malých lokálnych modelov môžu byť nepresné alebo príliš stručné. Aplikácia zobrazuje zdroje, aby bolo možné overiť tvrdenia. V plnom 10-otázkovom teste môže napríklad Gemma3 občas vynechať otázku o disjunktnosti; test preto vyžaduje aspoň 5 správnych otázok na model, pričom všetkých 10 je dostupných cez `--all-questions`.
- Model dostáva iba obmedzené kontextové okno. Pri 2048 a 4096 tokenoch sa úryvky aj história skracujú; prompt packer najprv skracuje text úryvkov a až potom uberá chunky. V benchmarku bolo pri všetkých kontextoch priemerne 6,00 použitých chunkov, ale pri 2048/4096 bol `context_truncated=true`. Pri 8192 je priestor väčší, ale spotreba RAM rastie.
- Výstupná rezerva sa odvodzuje od kontextu: 2048 → 1024 tokenov, 4096 → 1400 tokenov, 8192 → 3072 tokenov. Rovnakú rezervu dostanú všetky tri modely pri rovnakom kontexte. Pri 4096 sa bežne zmestí všetkých 6 úryvkov; pri 2048 sa texty úryvkov výraznejšie skracujú.
- `qwen3:4b` môže pri niektorých otázkach minúť celú výstupnú rezervu na uvažovanie. Aplikácia to deteguje, vyžiada krátku finálnu odpoveď a do benchmarku započíta obe volania. Toto je modelová vlastnosť tagu `qwen3:4b`, nie skrytý druhý model.
- Odhad tokenov pred volaním je približný; skutočný počet vstupných tokenov ukáže `prompt_eval_count` z Ollamy.
- 8B model môže byť na CPU pomalý. 4B modely by mali byť pohodlnejšie.
- Integrovaná GPU zdieľa RAM. GPU akcelerácia nie je podmienkou funkčnosti a Compose ju nevyžaduje.
- Benchmark nie je absolútne meranie kvality modelu; ovplyvňuje ho CPU, RAM, teplota, cache, verzia Ollamy a poradie modelov.
- Aplikácia je určená na lokálne jednopoužívateľské nasadenie. Nemá autentifikáciu, autorizáciu ani ochranu proti prompt injection z vložených dokumentov.
- Nie je implementované streamovanie odpovede; UI čaká na celú odpoveď.
- SQLite a vektorový index nie sú navrhnuté na vysokú konkurenciu viacerých používateľov súčasne.
- Pri zmene PDF/OWL sa index automaticky neobnoví; UI upozorní a ponúkne **Opätovnú indexáciu**.

## Konfigurácia

Predvolené hodnoty sú v `app/rag/config.py`:

- PDF priečinok: `/app/PDFs`
- OWL: `/app/company_server.owl`
- embedding: `bge-m3`
- generatívne modely: `qwen3:4b`, `gemma3:4b`, `llama3.1:8b-instruct-q4_K_M`
- predvolený model: `qwen3:4b`
- Ollama: `http://ollama:11434`
- predvolený kontext: 4096 tokenov; povolené 2048, 4096, 8192
- predvolený počet úryvkov: 6; povolené 4, 6, 8
- chunk: PDF 800 znakov / prekrytie 150; OWL 1200 znakov / prekrytie 150
- vektorový index: `/app/vector_store`
- SQLite: `/app/data/rag_chat.db`
- história: posledných 8 správ

Voliteľné premenné prostredia:

| Premenná | Význam |
|----------|--------|
| `OLLAMA_BASE_URL` | URL Ollama API |
| `EMBEDDING_MODEL` | embedding model, predvolene `bge-m3` |
| `GENERATION_MODELS` | čiarkou oddelený zoznam modelov |
| `DEFAULT_GENERATION_MODEL` | predvolený model v UI, predvolene `qwen3:4b` |
| `PDF_DIR` | alternatívny priečinok PDF (napr. lokálny vývoj) |
| `OWL_PATH` | alternatívna cesta k OWL |
| `VECTOR_STORE_DIR` | alternatívny priečinok indexu |
| `SQLITE_PATH` | alternatívna cesta k SQLite |
| `MODEL_KEEP_ALIVE` | Ollama keep-alive, predvolene `5m` |
| `OLLAMA_READ_TIMEOUT` | timeout čítania Ollama v sekundách, predvolene `900` |
| `EMBEDDING_READ_TIMEOUT` | timeout embeddingov v sekundách, predvolene `300` |
| `EMBEDDING_BATCH_SIZE` | veľkosť dávky embeddingov, predvolene `8` |
| `CHUNK_SIZE` | veľkosť PDF chunku v znakoch, predvolene `800` |
| `CHUNK_OVERLAP` | prekrytie PDF chunku v znakoch, predvolene `150` |

Lokálne spustenie mimo Dockeru (voliteľné):

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export OLLAMA_BASE_URL=http://localhost:11434
export PDF_DIR="$PWD/PDFs"
export OWL_PATH="$PWD/company_server.owl"
export VECTOR_STORE_DIR="$PWD/vector_store"
export SQLITE_PATH="$PWD/data/rag_chat.db"
streamlit run app/app.py
```

## Troubleshooting

### Ollama nie je dostupná

```bash
docker compose ps
docker compose logs ollama
docker compose up -d ollama
```

V UI je tlačidlo **Skontrolovať pripojenie znova**.

### Model nie je stiahnutý

UI zobrazí príkaz. Napríklad:

```bash
docker compose exec ollama ollama pull bge-m3
docker compose exec ollama ollama pull qwen3:4b
```

Po stiahnutí obnovte stav v bočnom paneli.

### Index sa nevytvoril

- Skontrolujte, či je `bge-m3` stiahnutý.
- Skontrolujte, či sú `PDFs/` a `company_server.owl` pripojené read-only.
- Pozrite varovania pri indexovaní; poškodené PDF sa preskočí.
- Pri neplatnom OWL aplikácia zobrazí chybu a nebude pokračovať.
- Skúste **Opätovná indexácia**.

### SQLite sa nedá otvoriť

Skontrolujte Docker volume `chat_db` a práva:

```bash
docker compose exec rag-app ls -la /app/data
```

### Model sa prepína dlho

Je to očakávané: Ollama uvoľní predchádzajúci model a načíta nový. Pri 8B modeli a CPU to môže trvať desiatky sekúnd. Aplikácia počas prepnutia zobrazuje spinner a upozornenie.

### Test zlyhal na odpovedi modelu

Pozrite odpoveď a zdroje. Malé modely môžu ignorovať štruktúrované fakty alebo uviesť nesprávnu pamäťovú kategóriu. Skontrolujte, či:

- je stiahnutý správny model,
- je rovnaký embedding `bge-m3`,
- je index aktuálny,
- beží model samostatne (nie paralelne s iným generatívnym modelom).

## Štruktúra projektu

```text
.
├── app/
│   ├── app.py
│   └── rag/
│       ├── __init__.py
│       ├── config.py
│       ├── pdf_loader.py
│       ├── ontology_loader.py
│       ├── chunking.py
│       ├── embeddings.py
│       ├── vector_store.py
│       ├── retrieval.py
│       ├── llm.py
│       ├── prompts.py
│       └── chat_store.py
├── PDFs/
│   └── 10 existujúcich PDF súborov
├── company_server.owl
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── test_rag.py
├── benchmark_rag.py
├── benchmark_results/
│   ├── run_2026-12-01_10-35-03/
│   └── run_2026-12-01_12-16-19/
├── docs/
│   ├── Dokumentacia_RAG.pdf
│   ├── generate_docs.py
│   ├── grafy/
│   ├── Používateľské rozhranie.png
│   └── Používateľské rozhranie 1.png
├── README.md
├── .gitignore
└── .dockerignore
```

Dokumentácia je v `docs/Dokumentacia_RAG.pdf`; generuje sa skriptom `docs/generate_docs.py` z reálnych benchmarkových a testovacích dát. Grafy sú v `docs/grafy/`.

Dáta mimo repozitára:

- Docker volume `ollama_data` — modely Ollama,
- Docker volume `rag_index` — vektorový index,
- Docker volume `chat_db` — SQLite databáza a testovacie artefakty.

## Použité technológie

- Python 3.11+
- Streamlit
- Ollama (`bge-m3`, `qwen3:4b`, `gemma3:4b`, `llama3.1:8b-instruct-q4_K_M`)
- pypdf
- rdflib
- SQLite + numpy (bez ChromaDB)
- matplotlib (benchmarkové a dokumentačné grafy)
- Docker Compose

Žiadne cloudové API, žiadne platené služby, žiadne odosielanie dokumentov mimo lokálneho stroja.
