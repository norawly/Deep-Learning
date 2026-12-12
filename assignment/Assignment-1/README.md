# Independent Work 1: Discretionary Access Control (DAC) model

Course: Information Security Risk Management and Compliance (AITU). Student: Zhengisbay Nurali, CS-2411. Variant 22: 8 users, 4 objects.

This folder is a different course from the Deep Learning project in the other branches.

Files:
- dac.py: access matrix generator and interactive session (read, write, grant, quit)
- test_dac.py: unit tests
- demo.py: scripted demo that makes the screenshots
- screenshots/: output screenshots used in the report
- IW1_DAC_Zhengisbay_CS-2411.docx: the report

Run (Python 3, no extra libraries):

    python3 dac.py -u 8 -o 4 --seed 17
    python3 test_dac.py
    python3 demo.py
