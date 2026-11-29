# syntax=docker/dockerfile:1

# Neo4j 5.26 is the LTS line currently used by this project. The build
# argument makes the patch/edition tag replaceable without editing this file:
#   docker build --build-arg NEO4J_VERSION=5.26.27-community .
ARG NEO4J_VERSION=5.26-community
FROM neo4j:${NEO4J_VERSION}

LABEL org.opencontainers.image.title="prototype-neo4j-apoc"
LABEL org.opencontainers.image.description="Neo4j Community with the matching bundled APOC Core plugin"

# APOC Core is bundled with the official Neo4j image in NEO4J_HOME/labs.
# Copying that JAR guarantees that the APOC and Neo4j versions are compatible
# and avoids downloading a plugin whenever the container starts.
RUN cp /var/lib/neo4j/labs/apoc-* /var/lib/neo4j/plugins/

# Load only the APOC package used by EntityQueryService. subgraphAll uses
# Neo4j internals, so the path package also has to be unrestricted.
ENV NEO4J_dbms_security_procedures_allowlist="apoc.path.*,apoc.version" \
    NEO4J_dbms_security_procedures_unrestricted="apoc.path.*"

# Authentication (NEO4J_AUTH), advertised addresses and persistent volumes
# are runtime concerns and should be configured through Docker Compose.
EXPOSE 7474 7687

# Keep the ENTRYPOINT and CMD supplied by the official Neo4j image.
