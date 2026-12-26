FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

# The package comes from the build context, so the image runs this checkout.
# The OpenAI-compatible chat engine and the failure line that ends a persona
# chain come from PyPI.
COPY . /src
RUN uv pip install --system --no-cache --prerelease=allow \
        '/src[a2a,mcp]' \
        ovos-openai-plugin \
        ovos-solver-failure-plugin \
    && rm -rf /src

ENV XDG_CONFIG_HOME=/config
WORKDIR /app

EXPOSE 8337

ENTRYPOINT ["ovos-persona-server", "--host", "0.0.0.0", "--port", "8337"]
