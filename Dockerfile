FROM python:3.9-slim
WORKDIR /app
RUN pip install fastapi
RUN pip install fastapi["standard"]
RUN pip install uvicorn
RUN pip install pillow
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
RUN pip install ultralytics
COPY . .
EXPOSE 80
CMD ["fastapi", "run", "/app/final_api.py", "--port", "80"]
