#!/usr/bin/env bash
# Pubblica Whisper tramite un Caddy già attivo in un altro progetto Docker.
# Uso: ./add-to-caddy.sh <indirizzo> [Caddyfile] [container-caddy]
set -euo pipefail

DOMAIN=${1:?Uso: ./add-to-caddy.sh <indirizzo> [Caddyfile] [container-caddy]}
CADDYFILE=${2:-/opt/n8n/Caddyfile}
CADDY=${3:-caddy}

if grep -qF "$DOMAIN {" "$CADDYFILE"; then
  echo "$DOMAIN è già presente in $CADDYFILE: non modifico nulla." >&2
  exit 1
fi

read -rp "Nome utente [whisper]: " AUTH_USER
AUTH_USER=${AUTH_USER:-whisper}
if [[ ! $AUTH_USER =~ ^[A-Za-z0-9._-]+$ ]]; then
  echo "Il nome utente può contenere solo lettere, numeri, punto, trattino e _." >&2
  exit 1
fi
while true; do
  read -rsp "Password: " PASS; echo
  read -rsp "Ripeti la password: " PASS2; echo
  [ -n "$PASS" ] && [ "$PASS" = "$PASS2" ] && break
  echo "Le password non coincidono o sono vuote, riprova."
done
HASH=$(docker exec "$CADDY" caddy hash-password --plaintext "$PASS")

BACKUP="$CADDYFILE.backup-$(date +%Y%m%d-%H%M%S)"
cp "$CADDYFILE" "$BACKUP"

# Il file è montato singolarmente nel container: va riscritto sul posto (>> e >),
# perché con mv o sed -i Caddy continuerebbe a vedere la versione vecchia.
cat >> "$CADDYFILE" <<EOF

$DOMAIN {
	basic_auth {
		$AUTH_USER $HASH
	}
	request_body {
		max_size 300MB
	}
	reverse_proxy whisper:8000
}
EOF

if ! OUT=$(docker exec "$CADDY" sh -c 'caddy validate --config /etc/caddy/Caddyfile && caddy reload --config /etc/caddy/Caddyfile' 2>&1); then
  cat "$BACKUP" > "$CADDYFILE"
  echo "$OUT" | tail -5 >&2
  echo "Configurazione rifiutata: ho ripristinato il Caddyfile originale." >&2
  exit 1
fi

echo
echo "Fatto. Apri: https://$DOMAIN"
echo "Copia di sicurezza del Caddyfile: $BACKUP"
