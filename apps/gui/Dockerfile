# Curling shot detector, frontend: the GUI (static pages in web/) and its gateway (nginx),
# which forwards /api/ to the backend API.
#
#   docker compose up -d --build        (from the repository root) then open http://localhost:8000/
#
# CSD_BACKEND_URL (scheme://host:port) says where the backend is. The default is the backend's
# container on the Docker network "csd" (docker-compose.yml).
FROM nginx:1.28.3-alpine

ENV CSD_BACKEND_URL=http://csd-backend:8001 \
    CSD_SINGLE_URL=http://csd-single:8102 \
    CSD_MULTI_URL=http://csd-multi:8103 \
    NGINX_ENTRYPOINT_LOCAL_RESOLVERS=1

COPY --chmod=755 gateway/18-csd-backend.envsh /docker-entrypoint.d/
COPY gateway/default.conf.template /etc/nginx/templates/
RUN rm -rf /usr/share/nginx/html/*
COPY web/ /usr/share/nginx/html/

EXPOSE 8000
