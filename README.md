# Resume Screener

## Description

This app allows hiring managers and recruiters to upload multiple resumes at a time from potential candidates. You can then input what skills or capabilites you are looking for and the system will return the resumes that match closest to your query. The test from the resume (PDF) is extracted and split into chunks where each text chunk is converted to a vector embedding and stored in the vector database (Pinecone). Queries are converted into vector embeddings and checked against the database for highest matches where resumes with the highest matches are returned and displayed from highest to lowest match.

## Why?

Hiring managers get hundreds of applications and resumes for one position where most resumes are only looked at for a very short period of time to filter out those that do not stand out. I created this app as a tool for hiring managers and recruiters to use to better narrow down their search for strong candidates using AI to reduce the amount of work needed to find eligible candidates.

# Tech Stack

- Frontend --> Python and Streamlit
- Backend --> Python
- Vector DB --> Pinecone
- Libraries --> os, pdfplumber, re

# How to run

This app is deployed on my huggingface!!
https://huggingface.co/spaces/luisct/resume-management-system
