# TXNomy Batch UI Dockerfile
# Multi-stage build for React + Vite frontend

# Build stage
FROM node:20-alpine as build

WORKDIR /app

# Copy package files first (for better layer caching)
COPY apps/batch-ui/package.json ./

# Install dependencies
RUN npm install --legacy-peer-deps

# Copy source code
COPY apps/batch-ui/ ./

# Build the application
RUN npm run build

# Production stage - serve with nginx
FROM nginx:alpine

# Install wget for healthchecks
RUN apk add --no-cache wget

# Copy built files to nginx
COPY --from=build /app/dist /usr/share/nginx/html

# Copy nginx configuration
COPY apps/batch-ui/nginx.conf /etc/nginx/conf.d/default.conf

EXPOSE 3000

CMD ["nginx", "-g", "daemon off;"]

