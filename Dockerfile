# Use an official Python runtime as a parent image, now with Python 3.10
FROM python:3.10-slim-bookworm

# Set the working directory in the container
WORKDIR /app

# Prevent python from writing pyc files
ENV PYTHONDONTWRITEBYTECODE 1
# Ensure python output is sent straight to the terminal
ENV PYTHONUNBUFFERED 1

# Install any needed packages specified in requirements.txt
# Copy requirements.txt first to leverage Docker cache
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the current directory contents into the container at /app
# This assumes your FastAPI app code (e.g., main.py) is in the root of your project
COPY . .

# Expose port 8000 (or whatever port your FastAPI app listens on)
EXPOSE 8000

# Run the FastAPI application with Uvicorn
# The command assumes your FastAPI app instance is named 'app' in 'main.py'
# Use --host 0.0.0.0 to make it accessible from outside the container
CMD ["gunicorn", "-k", "uvicorn.workers.UvicornWorker", "-w", "4", "-b", "0.0.0.0:8000", "main:app"]
