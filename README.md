# whisper-web

Interfaccia web per la trascrizione audio con [Whisper](https://github.com/openai/whisper), tramite [faster-whisper](https://github.com/SYSTRAN/faster-whisper). Permette di scegliere modello e lingua (l'italiano è selezionato di default) e funziona interamente in locale: l'audio non lascia il tuo computer.

## Funzionalità

- Caricamento file audio/video (drag & drop o selezione) oppure registrazione diretta dal microfono del browser
- Scelta del modello Whisper: `tiny`, `base`, `small`, `medium`, `large-v3-turbo`, `large-v3`
- Scelta della lingua (oltre 20 lingue, rilevamento automatico incluso)
- Modalità trascrizione o traduzione in inglese
- Trascrizione live con barra di avanzamento
- Download del risultato in `.txt`, `.srt`, `.vtt`

## Requisiti

- Python 3.9+
- ~1 GB di spazio libero per il modello `small` (i modelli più grandi richiedono più spazio)
- Non serve installare `ffmpeg`: la decodifica audio è gestita internamente da `faster-whisper`

## Installazione e avvio

```bash
python -m venv .venv
source .venv/bin/activate   # su Windows: .venv\Scripts\activate
pip install -r requirements.txt

uvicorn main:app --reload
```

Apri il browser su [http://localhost:8000](http://localhost:8000).

Al primo utilizzo di un modello, questo verrà scaricato automaticamente da Hugging Face e messo in cache (in genere in `~/.cache/huggingface`); le esecuzioni successive saranno immediate.

## Deploy su un server (es. Hetzner) per usarlo da iPhone

Requisiti sul server: Docker con Docker Compose, porte 80 e 443 libere e aperte nel firewall.

```bash
git clone -b claude/whisper-web-interface-xuzzdf https://github.com/Lorenzomeravillia/whisper-web.git
cd whisper-web
./install.sh                       # oppure: ./install.sh trascrivi.tuodominio.it
```

Lo script chiede un nome utente e una password, configura Caddy (HTTPS automatico con Let's Encrypt) e avvia tutto. Senza dominio usa l'indirizzo gratuito `whisper.<ip-con-trattini>.sslip.io`, che punta già al server. Alla fine stampa l'indirizzo da aprire su Safari.

- Su un server con 4 GB di RAM sono abilitati `tiny`, `base`, `small` e `medium` (vedi `WHISPER_MODELS` in `docker-compose.yml`). Il container è limitato a 3 GB.
- Per aggiornare: `git pull && docker compose up -d --build`.
- Se sul server gira già un Caddy in un altro progetto Docker (es. con n8n), usa `docker-compose.shared-caddy.yml` invece di `install.sh`: Whisper si aggancia alla rete di quel Caddy (variabile `CADDY_NETWORK`, default `n8n_default`) e `./add-to-caddy.sh whisper.tuodominio.it` aggiunge indirizzo e password al suo Caddyfile (default `/opt/n8n/Caddyfile`), con copia di sicurezza e ripristino automatico in caso di errore. Questa variante abilita anche `large-v3-turbo`: su un server da 4 GB aggiungi uno swap.
- Ogni trascrizione gira in un processo separato: la memoria del modello viene liberata alla fine.
- Per cambiare password: cancella `Caddyfile` e rilancia `./install.sh`.

## Note

- Il modello consigliato per l'italiano come compromesso tra velocità e qualità è **large-v3-turbo** (circa 2 GB di RAM, non traduce in inglese); **small** è più veloce e leggero, meno preciso.
- Se disponibile una GPU NVIDIA con CUDA e cuDNN configurati, l'app la userà automaticamente, altrimenti userà la CPU (quantizzazione int8).
- I file caricati vengono cancellati automaticamente al termine della trascrizione.
