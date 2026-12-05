import { app } from "../../../scripts/app.js";

// HappyWan Preview Reference To Video: one empty socket per media type; a new
// one appears as soon as the last is connected. Connected sockets are renumbered
// without gaps, so image_01 is always 图1, video_01 视频1, audio_01 音频1.
const NODE_NAME = "HappyWan Preview Reference To Video";
const MEDIA_INPUTS = {
    image: { type: "IMAGE", limit: 50 },
    video: { type: "VIDEO", limit: 10 },
    audio: { type: "AUDIO", limit: 10 },
};

function dynamicInputName(mediaType, index) {
    return `${mediaType}_${String(index).padStart(2, "0")}`;
}

export function stabilizeMediaInputs(node) {
    if (node._happywanStabilizing) {
        return;
    }
    node._happywanStabilizing = true;
    try {
        for (const [mediaType, config] of Object.entries(MEDIA_INPUTS)) {
            const pattern = new RegExp(`^${mediaType}_(\\d{2})$`);
            const matching = (node.inputs ?? [])
                .map((input, slot) => ({ input, slot }))
                .filter(({ input }) => pattern.test(input.name));

            const hasConnected = matching.some(({ input }) => input.link != null);
            const empty = matching.filter(({ input }) => input.link == null);
            const keep = hasConnected ? empty[empty.length - 1] : empty[0];
            for (const { slot } of empty.filter((entry) => entry !== keep).reverse()) {
                node.removeInput(slot);
            }

            const connected = (node.inputs ?? []).filter((input) => pattern.test(input.name) && input.link != null);
            connected.forEach((input, index) => {
                input.name = dynamicInputName(mediaType, index + 1);
                input.label = input.name;
                input.type = config.type;
            });

            const emptyInput = (node.inputs ?? []).find((input) => pattern.test(input.name) && input.link == null);
            if (connected.length < config.limit) {
                if (emptyInput) {
                    emptyInput.name = dynamicInputName(mediaType, connected.length + 1);
                    emptyInput.label = emptyInput.name;
                    emptyInput.type = config.type;
                } else {
                    node.addInput(dynamicInputName(mediaType, connected.length + 1), config.type);
                }
            } else if (emptyInput) {
                node.removeInput(node.inputs.indexOf(emptyInput));
            }
        }
    } finally {
        node._happywanStabilizing = false;
    }
    node.graph?.setDirtyCanvas(true, true);
}

function scheduleStabilize(node) {
    if (node._happywanStabilizeTimer != null) {
        window.clearTimeout(node._happywanStabilizeTimer);
    }
    node._happywanStabilizeTimer = window.setTimeout(() => {
        node._happywanStabilizeTimer = null;
        stabilizeMediaInputs(node);
    }, 32);
}

app.registerExtension({
    name: "Wan3API.HappyWanDynamicInputs",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== NODE_NAME) {
            return;
        }
        const originalOnNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const result = originalOnNodeCreated?.apply(this, arguments);
            stabilizeMediaInputs(this);
            return result;
        };
        const originalOnConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            const result = originalOnConfigure?.apply(this, arguments);
            scheduleStabilize(this);
            return result;
        };
        const originalOnConnectionsChange = nodeType.prototype.onConnectionsChange;
        nodeType.prototype.onConnectionsChange = function () {
            const result = originalOnConnectionsChange?.apply(this, arguments);
            scheduleStabilize(this);
            return result;
        };
    },
});
