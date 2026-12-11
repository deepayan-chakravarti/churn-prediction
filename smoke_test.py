import sys
from src.logger import logging
from src.exceptions import CustomException

try:
    logging.info("smoke test has begun")
    1/0
except Exception as e:
    raise CustomException(e, sys)