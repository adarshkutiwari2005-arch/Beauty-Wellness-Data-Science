WEEK 1 BEAUTY & WELLNESS DATA SCIENCE PROJECT

FILES
- Week_1_Beauty_Wellness_Data_Science_Report.docx : project report
- beauty_review_analysis.py : runnable analysis script
- beauty_wellness_sample_reviews.csv : synthetic demo data

SETUP
1. Install Python 3.10+
2. Open terminal in this folder
3. Install dependencies:
   python -m pip install pandas numpy matplotlib seaborn scikit-learn
4. Run:
   python beauty_review_analysis.py

CUSTOM DATA
python beauty_review_analysis.py --input your_reviews.csv --output results

Required CSV columns:
review_id, brand, product, category, rating, price_inr, review_text, channel

IMPORTANT
The supplied sample CSV is synthetic and only demonstrates the workflow.
Do not report its results as real consumer research. Use permissioned, representative
data for a real analysis. Rating-derived sentiment labels are only proxy labels.
