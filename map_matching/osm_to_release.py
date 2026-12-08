import argparse
import json
from .osm_adapter import load_osm_xml, write_release_road_file


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--osm", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    network = load_osm_xml(args.osm)
    write_release_road_file(network, args.output)
    print(json.dumps({"directed_links": len(network.roads), "output": args.output}))


if __name__ == "__main__":
    main()
