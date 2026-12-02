# The base image by digest, so every build starts from the same bytes; Dependabot moves the digest (docker
# ecosystem, after its 14-day cooldown) when python:3.14-slim is rebuilt.
FROM python:3.14-slim@sha256:22eafb370920ad8b429e0aec3fff433e0669968519f5d60469d83729c138b28b
WORKDIR /app
COPY pyproject.toml requirements-tested.txt README.md LICENSE ./
COPY semcache ./semcache
RUN pip install --no-cache-dir . -c requirements-tested.txt && useradd --uid 10001 --create-home semcache
USER 10001
EXPOSE 8080
CMD ["semcache", "--host", "0.0.0.0", "--port", "8080"]
