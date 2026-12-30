from functools import lru_cache
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
PUBLIC_DIR = BASE_DIR / 'public'

model = joblib.load(BASE_DIR / 'Mental_Helth_Model.pkl')
top_countries = ['Other','India','USA','Canada','Australia','UK','Germany','Mexico','Turkey','France']

app = FastAPI(title='Student Mental Health Predictor')


#A first Pydantic Model
class StudentData(BaseModel):
    age                     : int = Field(..., ge=10, le=100)
    gender                  : Literal['Male', 'Female']
    country                 : str
    academic_level          : Literal['Undergraduate', 'Graduate', 'High School']
    most_used_platform      : Literal['Facebook', 'LinkedIn', 'Instagram', 'Snapchat','Twitter','YouTube', 'TikTok', 'LINE', 'KakaoTalk', 'VKontakte', 'WhatsApp','WeChat']
    purpose_of_use          : Literal['Networking', 'Education', 'Entertainment', 'News']
    avg_daily_usage_hours   : float = Field(..., ge=0, le=24)
    daily_unlocks           : int   = Field(..., ge=0)
    study_hours             : float = Field(..., ge=0, le=24)
    physical_activity_hours : float = Field(..., ge=0, le=24)
    sleep_hours_per_night   : float = Field(..., ge=0, le=24)
    stress_level            : Literal['Medium', 'Low', 'Very High', 'High']




# Describe what we send back
class PredictionResponse(BaseModel):
    predicted_mental_health_score:float
    #6.777777 -> float




# Vercel serves the files in public/ itself. These routes serve them locally and on Render.
@app.api_route('/', methods=['GET', 'HEAD'], include_in_schema=False)
def home():
    return FileResponse(PUBLIC_DIR / 'index.html')


@app.get('/style.css', include_in_schema=False)
def styles():
    return FileResponse(PUBLIC_DIR / 'style.css')


@app.get('/script.js', include_in_schema=False)
def script():
    return FileResponse(PUBLIC_DIR / 'script.js')


# Preview picture that LinkedIn shows for the link.
@app.api_route('/og-image.png', methods=['GET', 'HEAD'], include_in_schema=False)
def preview_image():
    return FileResponse(PUBLIC_DIR / 'og-image.png')


# Runs one sample prediction per server start, so the visitor's first one is fast.
@lru_cache(maxsize=1)
def warm_up():
    predict(StudentData(
        age=20, gender='Female', country='India', academic_level='Undergraduate',
        most_used_platform='Instagram', purpose_of_use='Education',
        avg_daily_usage_hours=4, daily_unlocks=50, study_hours=4,
        physical_activity_hours=1, sleep_hours_per_night=7, stress_level='Medium',
    ))
    return True


# The page calls this as soon as it opens.
@app.get('/health')
def health():
    warm_up()
    return {'status': 'ok', 'message': 'Student Mental Health Predictor API is running'}


@app.post('/predict', response_model=PredictionResponse) #6.77777
def predict(data: StudentData):
   
   country_group = data.country if data.country in top_countries else "Other"

   input_row = pd.DataFrame([{
        'Age'                       :data.age,
        'Gender'                    :data.gender,
        'Country'                   :data.country,
        'Academic_Level'            :data.academic_level,
        'Most_Used_Platform'        :data.most_used_platform,
        'Purpose_Of_Use'            :data.purpose_of_use,
        'Avg_Daily_Usage_Hours'     :data.avg_daily_usage_hours,
        'Daily_Unlocks'             :data.daily_unlocks,
        'Study_Hours'               :data.study_hours,
        'Physical_Activity_Hours'   :data.physical_activity_hours,
        'Sleep_Hours_Per_Night'     :data.sleep_hours_per_night,
        'Stress_Level'              :data.stress_level,
        'Grouped_countries'         :country_group
   }])

   prediction = model.predict(input_row)[0] #6.77
   return PredictionResponse(predicted_mental_health_score=round(float(prediction),2))