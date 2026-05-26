build:
	docker compose build

run:
	docker compose run --rm news-agent

stop:
	docker compose down

logs:
	docker compose logs -f

shell:
	docker compose run --rm news-agent /bin/bash

clean:
	docker compose down --rmi all --volumes
