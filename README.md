# DTSC-3601-Final-Project (NoParking)
# Final project repository for DTSC 3601 and 3602

NoParking is a project about Charlotte traffic near the University of Charlotte at North Carolina. It predicts traffic levels and speeds at selected key intersections around UNC Charlotte that commuters often drive through. Our goal is to help students and other commuters understand how traffic may change depending on the location, day, and time. A student who drives to campus at different hours can use the project to explore whether a particular road may be busy. This is a historical-data prediction tool, not a live navigation app or a perfect guarantee of current conditions. The project brings together two kinds of information. TomTom sample records include the observed traffic speed, the free-flow speed (how fast vehicles move under typical conditions), coordinates, and time information. North Carolina Department of Transportation (NCDOT) records provide AADT, or annual average daily traffic volume as a measure of historical traffic. The program also marks certain UNC Charlotte school holidays. These values become inputs to an XGBoost regression model, which learns to predict road speed in miles per hour. The predicted speed is then compared with free-flow speed to report Low, Medium, or High Traffic for users.

## Installation and Files
Install Python 3.11 or newer and Git, open a terminal, and run the following commands in a folder where you want the  project saved:
git clone https://github.com/Beansproutss/DTSC-3601-Final-Project.git
cd DTSC-3601-Final-Project
pip install -r requirements.txt 
This will save the code files to your local device as well as install the required dependencies to run it.
python bin/run_pipeline.py 
This will run our sample pipeline provided as an example.

The requirements file lists xgboost, numpy, scikit-learn, pandas, and boto3. The demonstration script uses local files, so you do not need a TomTom API key to run it. Make sure bin/sample_data.csv and bin/sample_ncdot_data.csv are beside bin/run_pipeline.py. The first CSV contains sample TomTom-style speed records; the second contains NCDOT road-count records.

## How to use the project
Running the “python bin/run_pipeline.py” command starts the entire sample pipeline. It loads the provided CSVs, adds NCDOT location coordinates, marks school holidays, matches the two sources, trains the model, prints evaluation scores, and then predicts traffic for one example location and time. 

To change the example, edit the final predict_custom_traffic(...) call in bin/run_pipeline.py. The project supports location IDs 1-10 and timestamps as a string; the existing example uses ID 2 (University Village Boulevard near 7 -Eleven) and 2026-10-19 19:00:00. The sample records for this pipeline are from October, so the documentation does not claim reliable predictions for other months. For a more detailed description of how to customize the code for your own use, please visit the Example section!

## Usage
"NoParking" can be used to predict traffic surrounding the UNC Charlotte campus for different days/times.
The focus was on roads surrounding campus such as John Kirk Drive (Near lot 5A), which is listed as ID: 0 in the TomTom API where we got our historical data.
Continued list of included roads and their ID's:

1: University City BLVD #1 Close to Cicis and Goodwill

2: University Village BLVD #2 Close to 7-Eleven

3: Intersection of University City BLVD and East Mallard Creek Church Road

4: University City BLVD #3 close to East Deck and Circle K

5: Intersection of University City BLVD and Shopping Center Drive

6: East W T Harris BLVD near Don Pedro Mexican Restaurant

7: East W T Harris BLVD near Ashley HomeStore

8: North Tryon St near The WearHouse store

9: Johnson Alumni Way near Shane's Rib Shack

10: North Tryon Street near Chipotle and Atrium Health Urgent Care

Users will be able to input a Location ID, year, month, day, and our model will output whether a road is heavily congested, moderately congested, or low congestion. 
Timestamp should be in this datetime format (year-month-day) with a 24-hour clock time system. Formatted as a string.
Example: 2026-10-26 14:00:00

## Get Started Example
To access sample data go to folder labeled sample_data
Please run and read all of the directions above before testing sample_data!!

Open the repository folder in VS Code to create a new file, where you can run our example! (If you cannot find the folder, in your terminal, after using cd to our repo, run "code ." This should open VS Code to the folder!)

import pandas as pd

## 1. Import custom pipeline functions from src/
from src.traffic_pipeline import (
    school_holiday_check,
    combine_dataframes,
    extract_ncdot_traffic_data,
    preprocess_train_data,
    evaluate_model,
    predict_custom_traffic
)

## 2. Load the datasets using your local file paths 
df_tomtom = pd.read_csv(r"your_file_path_sample_data.csv")
ncdot_df = pd.read_csv(r"your_file_path_sample_ncdot_df")

ncdot_df = extract_ncdot_traffic_data(ncdot_df)
df_with_holidays = school_holiday_check(df_tomtom)
combined_df = combine_dataframes(df_with_holidays, ncdot_df)

## 3. to train and save the model once in the notebook:
model, X_test, y_test = preprocess_train_data(combined_df)

## 4. Test any location ID and timestamp
predicted_speed, traffic_condition = predict_custom_traffic(
    model, 
    location_id=2, 
    timestamp_str="2026-10-19 19:00:00"
)

## Contributing
Interested in contributing? Email one of the creators to get started!

## License
‘NoParking’ was created by Isabella Broughton, Caleb Brown, Nirali Patel, and Addy Tran. It is licensed under the terms of the Apache 2.0 license. Allows people to use, change, and share our code while keeping the required copyright, license, and attribution notices. To see what Apache 2.0 allows in detail go here: https://github.com/Beansproutss/DTSC-3601-Final-Project/blob/main/LICENSE

## Questions
For any questions or suggestions, please contact one of the following creators.

ibrought@charlotte.edu - Isabella Broughton

cbrow407@charlotte.edu - Caleb Brown

npate231@charlotte.edu - Nirali Patel

atran50@charlotte.edu - Addy Tran