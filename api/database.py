from psycopg2.extras import Json
import os
import psycopg2
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


def get_connection():

    connection = psycopg2.connect(
        host=os.getenv("DB_HOST"),
        port=os.getenv("DB_PORT"),
        database=os.getenv("DB_NAME"),
        user=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD")
    )

    return connection


def test_connection():

    connection = None

    try:
        connection = get_connection()

        print("PostgreSQL connection successful!")

        return True

    except Exception as e:
        print("Database connection failed:", e)

        return False

    finally:
        if connection is not None:
            connection.close()


def save_prediction(
    model_type,
    input_data,
    prediction,
    confidence=None,
    model_name=None
):
    connection = None

    try:
        connection = get_connection()

        with connection.cursor() as cursor:

            cursor.execute(
                """
                INSERT INTO prediction_records
                (
                    model_type,
                    input_data,
                    prediction,
                    confidence,
                    model_name
                )
                VALUES (%s, %s, %s, %s, %s)
                RETURNING id;
                """,
                (
                    model_type,
                    Json(input_data),
                    str(prediction),
                    confidence,
                    model_name
                )
            )

            record_id = cursor.fetchone()[0]

        connection.commit()

        return record_id

    except Exception:
        if connection is not None:
            connection.rollback()
        raise

    finally:
        if connection is not None:
            connection.close()

