from core.datamaker import DataMaker


def main():

    maker = DataMaker(
        ticker="BTC-USD"
    )

    maker.run()


if __name__ == "__main__":
    main()