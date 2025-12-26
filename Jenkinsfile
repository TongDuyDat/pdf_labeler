pipeline {
    agent any
    stages {
        stage('Init') {
            steps {
                echo 'Testing..'
                telegramSend(message: 'Building Job Labeler - Web...', chatId: -740504133)
            }
        }
        stage ('Deployments') {
            steps {
                echo 'Deploying to Production environment...'
                echo 'Copy project over SSH...'
                sshPublisher(publishers: [
                    sshPublisherDesc(
                        configName: 'k8sbiai2',
                        transfers:
                            [sshTransfer(
                                cleanRemote: false,
                                excludes: '',
                                execCommand: "docker build -t pdf-labeler ./thinklabsdev/pdf-labelerCI/ --no-cache \
                                    && docker service rm pdf-labeler_web || true \
                                    && docker run -d --name pdf_labeler --gpus all -p 8511:8511 -v /root/pdf_labeler/app/output:/app/output pdf-labeler \
                                    && rm -rf ./thinklabsdev/pdf-labelerCIB \
                                    && mv ./thinklabsdev/pdf-labelerCI/ ./thinklabsdev/pdf-labelerCIB",
                                execTimeout: 1200000,
                                flatten: false,
                                makeEmptyDirs: false,
                                noDefaultExcludes: false,
                                patternSeparator: '[, ]+',
                                remoteDirectory: './thinklabsdev/pdf-labelerCI',
                                remoteDirectorySDF: false,
                                removePrefix: '',
                                sourceFiles: '*, app/, server/, webpack/'
                            )],
                        usePromotionTimestamp: false,
                        useWorkspaceInPromotion: false,
                        verbose: false
                    )
                ])
                telegramSend(message: 'Build Job Labeler - Web - STATUS: $BUILD_STATUS!', chatId: -740504133)
            }
        }
    }
}