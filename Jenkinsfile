pipeline {
    agent any

   // environment {
        // // ---------------------------------------------------------
        // // Configuration Variables - Update these with your details
        // // ---------------------------------------------------------
        // DOCKER_IMAGE       = 'project-r'
        // AWS_ACCOUNT_ID     = '<YOUR_AWS_ACCOUNT_ID>'        // e.g., '123456789012'
        // AWS_REGION         = 'us-east-1'                    // e.g., 'eu-north-1'
        // ECR_REPO_NAME      = 'project-r-ecr'                // Must exist in your AWS ECR
        // ECS_CLUSTER        = '<YOUR_ECS_CLUSTER_NAME>'      // e.g., 'project-r-cluster'
        // ECS_SERVICE        = '<YOUR_ECS_SERVICE_NAME>'      // e.g., 'project-r-service'
        // AWS_CREDENTIALS_ID = 'aws-project-r'                // Jenkins AWS Credentials ID

        // // SonarQube configuration (must match Jenkins System & Global Tool settings)
        // SONAR_SERVER_NAME  = 'sonarqube-server'             // Manage Jenkins -> System -> SonarQube servers
        // SONAR_SCANNER_TOOL = 'sonarqube-scanner'            // Manage Jenkins -> Tools -> SonarQube Scanner
        // SONAR_PROJECT_KEY  = 'project-r-rag'

        // // Dynamic variables
        // IMAGE_TAG          = "v${env.BUILD_ID}"
        // ECR_REGISTRY       = "${AWS_ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com"
  //  }

    stages {
        stage('Checkout Code') {
            steps {
                checkout scm
            }
        }

    //     stage('SonarQube Analysis') {
    //         // ---------------------------------------------------------
    //         // Pre-requisites:
    //         // 1. SonarQube Scanner plugin installed in Jenkins
    //         // 2. SonarQube server configured: Manage Jenkins -> System -> SonarQube servers
    //         // 3. SonarScanner tool configured: Manage Jenkins -> Tools -> SonarQube Scanner
    //         // ---------------------------------------------------------
    //         steps {
    //             script {
    //                 def scannerHome = tool "${SONAR_SCANNER_TOOL}"
    //                 withSonarQubeEnv("${SONAR_SERVER_NAME}") {
    //                     sh """
    //                         ${scannerHome}/bin/sonar-scanner \
    //                             -Dsonar.projectKey=${SONAR_PROJECT_KEY} \
    //                             -Dsonar.sources=. \
    //                             -Dsonar.exclusions=venv/**,.venv/**,__pycache__/**,tests/**,templates/** \
    //                             -Dsonar.python.version=3.11
    //                     """
    //                 }
    //             }
    //         }
    //     }

    //     stage('Build Docker Image') {
    //         // ---------------------------------------------------------
    //         // Pre-requisite: The Jenkins container (Dockerfile.jenkins)
    //         // must have Docker CLI installed and /var/run/docker.sock mounted.
    //         // ---------------------------------------------------------
    //         steps {
    //             script {
    //                 echo "Building Docker Image: ${DOCKER_IMAGE}:${IMAGE_TAG}"
    //                 sh "docker build -t ${DOCKER_IMAGE}:${IMAGE_TAG} ."

    //                 // Tag image for AWS ECR
    //                 sh "docker tag ${DOCKER_IMAGE}:${IMAGE_TAG} ${ECR_REGISTRY}/${ECR_REPO_NAME}:${IMAGE_TAG}"
    //                 sh "docker tag ${DOCKER_IMAGE}:${IMAGE_TAG} ${ECR_REGISTRY}/${ECR_REPO_NAME}:latest"
    //             }
    //         }
    //     }

    //     stage('Push to AWS ECR') {
    //         // ---------------------------------------------------------
    //         // Pre-requisites:
    //         // 1. AWS CLI installed in the Jenkins container
    //         // 2. 'AWS Credentials' plugin installed & credentialsId configured
    //         // ---------------------------------------------------------
    //         steps {
    //             withCredentials([[
    //                 $class: 'AmazonWebServicesCredentialsBinding',
    //                 credentialsId: "${AWS_CREDENTIALS_ID}"
    //             ]]) {
    //                 script {
    //                     echo "Logging into AWS ECR..."
    //                     sh "aws ecr get-login-password --region ${AWS_REGION} | docker login --username AWS --password-stdin ${ECR_REGISTRY}"

    //                     echo "Pushing Docker images to ECR..."
    //                     sh "docker push ${ECR_REGISTRY}/${ECR_REPO_NAME}:${IMAGE_TAG}"
    //                     sh "docker push ${ECR_REGISTRY}/${ECR_REPO_NAME}:latest"
    //                 }
    //             }
    //         }
    //     }

    //     stage('Deploy to ECS Fargate') {
    //         steps {
    //             withCredentials([[
    //                 $class: 'AmazonWebServicesCredentialsBinding',
    //                 credentialsId: "${AWS_CREDENTIALS_ID}"
    //             ]]) {
    //                 script {
    //                     echo "Deploying to AWS ECS Fargate..."
    //                     sh """
    //                         aws ecs update-service \
    //                             --cluster ${ECS_CLUSTER} \
    //                             --service ${ECS_SERVICE} \
    //                             --force-new-deployment \
    //                             --region ${AWS_REGION}
    //                     """
    //                 }
    //             }
    //         }
    //     }
    // }

    // post {
    //     always {
    //         // Clean up locally tagged images to avoid filling Jenkins disk
    //         sh """
    //             docker rmi -f ${DOCKER_IMAGE}:${IMAGE_TAG} \
    //                 ${ECR_REGISTRY}/${ECR_REPO_NAME}:${IMAGE_TAG} \
    //                 ${ECR_REGISTRY}/${ECR_REPO_NAME}:latest || true
    //         """
    //     }
    }
}
