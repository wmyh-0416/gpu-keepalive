.PHONY: build start status stop logs clean

build:
	./gpu_keepalive.sh build

start:
	./gpu_keepalive.sh start

status:
	./gpu_keepalive.sh status

stop:
	./gpu_keepalive.sh stop

logs:
	./gpu_keepalive.sh logs

clean:
	./gpu_keepalive.sh clean
