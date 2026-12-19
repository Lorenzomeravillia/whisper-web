#!/usr/bin/env bash
# Installa Whisper Web sul server: HTTPS automatico (Caddy) + password.
# Uso: ./install.sh [dominio]   (senza dominio usa un indirizzo gratuito sslip.io)
set -euo pipefail
cd "$(dirname "$0")"

if ! docker compose version >/dev/null 2>&1; then
  echo "Errore: Docker Compose non trovato." >&2
  exit 1
fi

if [ -z "$(docker compose ps -q caddy 2>/dev/null)" ] && ss -tlnH '( sport = :80 or sport = :443 )' | grep -q .; then
  echo "Errore: le porte 80/443 sono già occupate da un altro programma:" >&2
  ss -tlnp '( sport = :80 or sport = :443 )' >&2
  echo "Mandami questo output: va integrato con il proxy già presente." >&2
  exit 1
fi

if [ ! -f Caddyfile ]; then
  IP=$(hostname -I | awk '{print $1}')
  DOMAIN=${1:-whisper.${IP//./-}.sslip.io}

  read -rp "Nome utente per l'accesso [whisper]: " AUTH_USER
  AUTH_USER=${AUTH_USER:-whisper}
  while true; do
    read -rsp "Password: " PASS; echo
    read -rsp "Ripeti la password: " PASS2; echo
    [ -n "$PASS" ] && [ "$PASS" = "$PASS2" ] && break
    echo "Le password non coincidono o sono vuote, riprova."
  done
  HASH=$(docker run --rm caddy:2 caddy hash-password --plaintext "$PASS")

  cat > Caddyfile <<EOF
$DOMAIN {
	encode gzip
	basic_auth {
		$AUTH_USER $HASH
	}
	request_body {
		max_size 300MB
	}
	reverse_proxy whisper:8000
}
EOF
  echo "Configurazione creata per https://$DOMAIN"
fi

docker compose up -d --build

DOMAIN=$(head -1 Caddyfile | awk '{print $1}')
echo
echo "Fatto. Apri dall'iPhone: https://$DOMAIN"
echo "(il primo avvio del certificato HTTPS può richiedere un minuto)"
