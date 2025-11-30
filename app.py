from flask import Flask, render_template, request, jsonify
import os
import PyPDF2
from docx import Document
import spacy
from collections import Counter
import json
import matplotlib 
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import io
import base64
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Ensure upload folder exists
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Load spaCy model
try:
    nlp = spacy.load('en_core_web_sm')
except:
    import subprocess
    subprocess.run(['python', '-m', 'spacy', 'download', 'en_core_web_sm'])
    nlp = spacy.load('en_core_web_sm')

def extract_text_from_pdf(file_path):
    with open(file_path, 'rb') as file:
        reader = PyPDF2.PdfReader(file)
        text = ''
        for page in reader.pages:
            text += page.extract_text() or ''
    return text

def extract_text_from_docx(file_path):
    doc = Document(file_path)
    return '\n'.join(paragraph.text for paragraph in doc.paragraphs)

def extract_skills(text):
    doc = nlp(text.lower())
    skills = []
    
    # Extract noun phrases and named entities
    for chunk in doc.noun_chunks:
        if len(chunk.text.split()) <= 3:  # Consider phrases with up to 3 words
            skills.append(chunk.text.strip())
    
    # Extract specific POS tags
    for token in doc:
        if token.pos_ in ['NOUN', 'PROPN'] and len(token.text) > 2:  # Filter out short words
            skills.append(token.lemma_)
    
    # Count and get most common skills
    skill_counter = Counter(skills)
    return [skill for skill, _ in skill_counter.most_common(20)]  # Return top 20 skills

def calculate_similarity(resume_text, jd_text):
    vectorizer = TfidfVectorizer(stop_words='english')
    try:
        tfidf_matrix = vectorizer.fit_transform([resume_text, jd_text])
        similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])
        return round(similarity[0][0] * 100, 2)
    except:
        return 0

def create_pie_chart(match_percentage):
    plt.figure(figsize=(6, 6))
    labels = ['Matched', 'Not Matched']
    sizes = [match_percentage, 100 - match_percentage]
    colors = ['#4CAF50', '#F44336']
    plt.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
    plt.axis('equal')
    
    # Save plot to a bytes buffer
    img = io.BytesIO()
    plt.savefig(img, format='png')
    img.seek(0)
    plt.close()
    
    # Convert to base64 for embedding in HTML
    return base64.b64encode(img.getvalue()).decode('utf-8')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    if 'resume' not in request.files or 'job_description' not in request.files:
        return jsonify({'error': 'Missing files'}), 400
    
    resume_file = request.files['resume']
    jd_file = request.files['job_description']
    
    if resume_file.filename == '' or jd_file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
    
    # Save files
    resume_path = os.path.join(app.config['UPLOAD_FOLDER'], resume_file.filename)
    jd_path = os.path.join(app.config['UPLOAD_FOLDER'], jd_file.filename)
    
    resume_file.save(resume_path)
    jd_file.save(jd_path)
    
    # Extract text
    resume_text = ''
    jd_text = ''
    
    if resume_file.filename.endswith('.pdf'):
        resume_text = extract_text_from_pdf(resume_path)
    elif resume_file.filename.endswith(('.docx', '.doc')):
        resume_text = extract_text_from_docx(resume_path)
    
    if jd_file.filename.endswith('.pdf'):
        jd_text = extract_text_from_pdf(jd_path)
    elif jd_file.filename.endswith(('.txt', '.docx', '.doc')):
        if jd_file.filename.endswith(('.docx', '.doc')):
            jd_text = extract_text_from_docx(jd_path)
        else:
            jd_text = jd_file.read().decode('utf-8')
    
    # Process files
    resume_skills = extract_skills(resume_text)
    jd_skills = extract_skills(jd_text)
    
    # Calculate matching skills
    matched_skills = list(set(resume_skills) & set(jd_skills))
    match_percentage = calculate_similarity(' '.join(resume_skills), ' '.join(jd_skills))
    
    # Create pie chart
    pie_chart = create_pie_chart(match_percentage)
    
    # Clean up
    os.remove(resume_path)
    os.remove(jd_path)
    
    return jsonify({
        'resume_skills': resume_skills,
        'jd_skills': jd_skills,
        'matched_skills': matched_skills,
        'match_percentage': match_percentage,
        'pie_chart': pie_chart
    })

if __name__ == '__main__':
    app.run(debug=True)
