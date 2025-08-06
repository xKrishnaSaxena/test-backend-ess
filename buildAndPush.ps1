docker build -t aibesvc -f .\Dockerfile . --no-cache
docker tag aibesvc zwregistry.azurecr.io/aibesvc:DEV-1.0.11
docker push zwregistry.azurecr.io/aibesvc:DEV-1.0.11